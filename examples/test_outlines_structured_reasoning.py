from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quick test: Outlines JSON-constrained decoding for structured reasoning"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="HF model id (tested with Qwen/Qwen3-VL-4B-Instruct)",
    )
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Question text (image is not used in this minimal test)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3,
        help="Limit number of reasoning steps in JSON schema",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max new tokens for generation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        from transformers import AutoProcessor, AutoModelForImageTextToText
        import outlines
        from outlines.generate import json as ol_json
        from outlines.models.transformers import Transformers as OLTransformers
        from outlines.generator import Generator, JsonSchema
    except Exception as exc:  # pragma: no cover - dependency missing
        print(f"Missing dependencies: {exc}. Please `pip install outlines transformers`", file=sys.stderr)
        return 2

    args = build_parser().parse_args(argv)

    # Load model + tokenizer via processor
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        except Exception:
            pass
        model = model.eval().to("cuda")
    else:
        model = model.eval()

    # Build Outlines model wrapper (API: class Transformers)
    ol_model = OLTransformers(model, processor.tokenizer)

    # JSON schema for structured reasoning steps
    schema: dict[str, Any] = {
        "type": "array",
        "maxItems": args.max_steps,
        "items": {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "minimum": 1},
                "statement": {"type": "string"},
                "needs_vision": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["index", "statement", "needs_vision"],
            "additionalProperties": False,
        },
    }

    # Compose a text-only prompt (image is intentionally omitted for this test)
    prompt = (
        "You are a careful multimodal reasoner following the CoRGI protocol. "
        "Given the question, produce a JSON array of reasoning steps. "
        f"Limit the number of steps to {args.max_steps}. "
        "Each item: index (1-based int), statement (concise), needs_vision (boolean), reason (short). "
        "Return JSON only.\n"
        f"Question: {args.question}\n"
    )

    # Build JSON generator and run
    gen = Generator(ol_model, JsonSchema(schema))
    try:
        output_text = gen({"text": prompt}, max_new_tokens=args.max_new_tokens, temperature=0.0)
    except TypeError:
        # In case the backend expects `max_tokens`
        output_text = gen({"text": prompt}, max_tokens=args.max_new_tokens, temperature=0.0)

    print("--- Raw model output ---")
    print(output_text)
    print("------------------------")

    # Validate JSON parseability
    try:
        payload = json.loads(output_text)
    except json.JSONDecodeError as exc:
        print(f"Not valid JSON: {exc}", file=sys.stderr)
        return 1

    # Minimal sanity checks
    if not isinstance(payload, list) or not payload:
        print("JSON is not a non-empty array; Outlines ran but constraints may have failed.", file=sys.stderr)
        return 1

    first = payload[0]
    if not isinstance(first, dict) or "index" not in first or "statement" not in first or "needs_vision" not in first:
        print("JSON schema fields missing in first item.", file=sys.stderr)
        return 1

    print("OK: Outlines produced valid structured JSON for reasoning steps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


