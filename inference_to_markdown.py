from __future__ import annotations

import argparse
import os
import random
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
import io
import base64

from corgi.qwen_client import Qwen3VLClient, QwenGenerationConfig
from corgi.pipeline import CoRGIPipeline, PipelineResult


DEFAULT_DATASET = "5CD-AI/Viet-ShareGPT-4o-Puzzle-VQA"


@dataclass
class Sample:
    idx: int
    image: Image.Image
    question: str
    uid: Optional[str] = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run CoRGI pipeline on a random subset of a HF dataset and export Markdown reports.",
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="HF dataset repo id")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to use")
    parser.add_argument("--num-pool", type=int, default=20, help="Number of random candidates to draw")
    parser.add_argument("--num-run", type=int, default=12, help="Number of samples to actually run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--outdir", type=Path, default=Path("reports"), help="Directory to save reports")
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Model id to use (defaults to Qwen3-VL-8B-Instruct)",
    )
    parser.add_argument(
        "--embed-images",
        action="store_true",
        help="Embed images as base64 data URIs into markdown instead of file links",
    )
    return parser


def _load_dataset(repo_id: str, split: str) -> "Dataset":  # type: ignore[name-defined]
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency missing
        raise RuntimeError(
            f"datasets library is required. Please install with `pip install datasets`. ({exc})"
        ) from exc
    ds = load_dataset(repo_id, split=split)
    return ds


def _try_open_image(img_obj) -> Optional[Image.Image]:
    # Accept PIL.Image, path str, or dict with 'path'
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, str) and img_obj:
        try:
            with Image.open(img_obj) as im:
                return im.convert("RGB")
        except Exception:
            return None
    if isinstance(img_obj, dict):
        path = img_obj.get("path") or img_obj.get("file")
        if isinstance(path, str):
            return _try_open_image(path)
    return None


def _extract_question(conversations) -> Optional[str]:
    if not conversations or not isinstance(conversations, (list, tuple)):
        return None
    # Prefer the first human/user turn
    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        sender = (turn.get("from") or turn.get("role") or "").lower()
        if sender in {"user", "human"}:
            text = (
                turn.get("value")
                or turn.get("content")
                or turn.get("text")
                or (turn.get("parts")[0] if isinstance(turn.get("parts"), list) and turn.get("parts") else None)
            )
            if isinstance(text, str) and text.strip():
                return text.strip()
    # Fallback to the very first item text-like
    first = conversations[0]
    if isinstance(first, dict):
        text = first.get("value") or first.get("content") or first.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return None


def sample_records(ds, num_pool: int, num_run: int, seed: int) -> List[dict]:
    total = len(ds)
    if total == 0:
        return []
    rng = random.Random(seed)
    pool_indices = rng.sample(range(total), k=min(num_pool, total))
    run_indices = pool_indices[: min(num_run, len(pool_indices))]
    return [ds[i] for i in run_indices]


def build_pipeline(model_id: str) -> CoRGIPipeline:
    config = QwenGenerationConfig(model_id=model_id)
    client = Qwen3VLClient(config=config)
    return CoRGIPipeline(vlm_client=client)


def _safe_filename(name: str) -> str:
    base = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip())
    return base or "sample"


def run_and_export(
    *,
    pipeline: CoRGIPipeline,
    sample: Sample,
    outdir: Path,
    max_steps: int = 4,
    max_regions: int = 1,
    embed_images: bool = False,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    sample_dir = outdir / f"sample_{sample.idx:03d}"
    sample_dir.mkdir(parents=True, exist_ok=True)

    result: PipelineResult = pipeline.run(
        image=sample.image,
        question=sample.question,
        max_steps=max_steps,
        max_regions=max_regions,
    )
    # Avoid pre-warming default model when importing gradio_app utilities
    os.environ.setdefault("CORGI_PREWARM", "0")
    from corgi.gradio_app import _prepare_ui_payload  # type: ignore
    payload: Dict[str, object] = _prepare_ui_payload(sample.image, result, max_slots=max_steps)

    # Helpers for embedding or linking images inline
    def _as_data_uri(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    def _img_md(img: Optional[Image.Image], rel_path: Path, caption: str) -> str:
        if embed_images and isinstance(img, Image.Image):
            return f"![{caption}]({_as_data_uri(img)})"
        return f"![{caption}]({str(rel_path)})"

    # Save input image for linking (even if embedding is on)
    input_img_path = sample_dir / "input.jpg"
    sample.image.save(input_img_path, format="JPEG")

    # Save & collect ROI overview and galleries
    roi_overview = payload.get("roi_overview")
    roi_overview_path: Optional[Path] = None
    if isinstance(roi_overview, Image.Image):
        roi_overview_path = sample_dir / "roi_overview.jpg"
        roi_overview.save(roi_overview_path, format="JPEG")

    roi_gallery = payload.get("roi_gallery")
    roi_imgs: List[Tuple[Path, str, Optional[Image.Image]]] = []
    if isinstance(roi_gallery, list):
        for idx, item in enumerate(roi_gallery, start=1):
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                continue
            img, caption = item
            if isinstance(img, Image.Image):
                p = sample_dir / f"roi_{idx:02d}.jpg"
                img.save(p, format="JPEG")
                roi_imgs.append((p, str(caption), img))

    # Save & collect final (key) evidence
    final_overview = payload.get("final_support_overview")
    final_overview_path: Optional[Path] = None
    if isinstance(final_overview, Image.Image):
        final_overview_path = sample_dir / "final_support_overview.jpg"
        final_overview.save(final_overview_path, format="JPEG")

    final_gallery = payload.get("final_support_gallery")
    final_imgs: List[Tuple[Path, str, Optional[Image.Image]]] = []
    if isinstance(final_gallery, list):
        for idx, item in enumerate(final_gallery, start=1):
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                continue
            img, caption = item
            if isinstance(img, Image.Image):
                p = sample_dir / f"final_{idx:02d}.jpg"
                img.save(p, format="JPEG")
                final_imgs.append((p, str(caption), img))

    # Compose markdown with inline visuals
    title = f"Sample {sample.idx:03d} — {sample.uid or ''}"
    md_lines: List[str] = [f"# {title}"]

    # Input
    md_lines.append("\n## Input")
    md_lines.append(f"**Question:** {sample.question}")
    md_lines.append(_img_md(sample.image, input_img_path.relative_to(sample_dir), "Input image"))

    # Step 1 — Structured Reasoning
    md_lines.append("\n## Step 1 — Structured Reasoning (JSON‑constrained)")
    md_lines.append("Mục tiêu: Trích xuất chuỗi bước suy luận có cấu trúc (ép JSON).")
    md_lines.append(str(payload.get("chain_markdown", "_No reasoning steps._")))

    # Step 2 — ROI Extraction
    md_lines.append("\n## Step 2 — ROI Extraction (batched)")
    md_lines.append("Mục tiêu: Xác định vùng ảnh then chốt cho các bước cần thị giác.")
    if roi_overview_path is not None:
        md_lines.append(_img_md(roi_overview if isinstance(roi_overview, Image.Image) else None, roi_overview_path.relative_to(sample_dir), "Annotated ROI overview"))
    md_lines.append("\n### Visual Evidence (per item)")
    evidence_text = str(payload.get("evidence_markdown", "")).strip()
    blocks = [b for b in evidence_text.split("\n\n") if b.strip()] if evidence_text else []
    for i, block in enumerate(blocks, start=1):
        md_lines.append(block)
        if i <= len(roi_imgs):
            p, caption, img = roi_imgs[i - 1]
            md_lines.append(_img_md(img, p.relative_to(sample_dir), caption))

    # Step 3 — Answer Synthesis
    md_lines.append("\n## Step 3 — Answer Synthesis")
    md_lines.append(str(payload.get("answer_markdown", "(no answer)")))
    md_lines.append(str(payload.get("answer_rationale_markdown", "_No rationale available._")))
    if final_overview_path is not None:
        md_lines.append(_img_md(final_overview if isinstance(final_overview, Image.Image) else None, final_overview_path.relative_to(sample_dir), "Key evidence overview"))
    if final_imgs:
        md_lines.append("\n### Key Evidence (selected)")
        for p, caption, img in final_imgs:
            md_lines.append(_img_md(img, p.relative_to(sample_dir), caption))

    # Prompts & Timing
    md_lines.append("\n## Prompts & Responses (debug)")
    md_lines.append(str(payload.get("chain_prompt", "")))
    md_lines.append(str(payload.get("roi_prompt", "")))
    md_lines.append(str(payload.get("evidence_prompt", "")))
    md_lines.append(str(payload.get("answer_prompt", "")))

    md_lines.append("\n## Timing")
    md_lines.append(str(payload.get("timing_markdown", "")))

    md_text = "\n\n".join(md_lines)
    md_path = sample_dir / "report.md"
    md_path.write_text(md_text, encoding="utf-8")
    return md_path


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    ds = _load_dataset(args.dataset, args.split)
    records = sample_records(ds, args.num_pool, args.num_run, args.seed)
    if not records:
        print("No records to process.")
        return 0

    pipeline = build_pipeline(args.model_id)

    md_paths: List[Path] = []
    for idx, rec in enumerate(records, start=1):
        img = _try_open_image(rec.get("image"))
        if img is None:
            continue
        question = _extract_question(rec.get("conversations")) or ""
        if not question.strip():
            continue
        uid = str(rec.get("id") or rec.get("uid") or rec.get("_id") or idx)
        sample = Sample(idx=idx, image=img, question=question.strip(), uid=uid)
        try:
            md_path = run_and_export(
                pipeline=pipeline,
                sample=sample,
                outdir=outdir,
                embed_images=bool(args.embed_images),
            )
            md_paths.append(md_path)
        except Exception as exc:  # pragma: no cover - robust export
            err_name = _safe_filename(f"error_{idx}")
            (outdir / f"{err_name}.log").write_text(str(exc), encoding="utf-8")
            continue

    # Combined markdown: concatenate full contents of each report
    combined_lines: List[str] = ["# Combined Report", ""]
    for i, path in enumerate(md_paths, start=1):
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            text = f"(Failed to read {path.name}: {exc})"
        # Add a section header and the full content
        combined_lines.append(f"\n---\n\n## Report {i}: {path.parent.name}")
        combined_lines.append(text)
    (outdir / "combined.md").write_text("\n\n".join(combined_lines), encoding="utf-8")
    print(f"Wrote {len(md_paths)} sample reports to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


