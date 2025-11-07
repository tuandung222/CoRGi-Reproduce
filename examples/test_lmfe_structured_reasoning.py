from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import torch
from PIL import Image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test lm-format-enforcer JSON-constrained decoding for structured reasoning (image+question)"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="HF model id",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Question text",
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
        default=384,
        help="Max new tokens for generation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        from transformers import AutoProcessor, AutoModelForImageTextToText
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_transformers_prefix_allowed_tokens_fn,
        )
    except Exception as exc:  # pragma: no cover - dependency missing
        print(
            f"Missing dependencies: {exc}. Please `pip install lm-format-enforcer transformers`",
            file=sys.stderr,
        )
        return 2

    args = build_parser().parse_args(argv)

    # Load model and processor
    processor = AutoProcessor.from_pretrained(args.model_id)
    # Fix padding warning for decoder-only models
    try:
        if hasattr(processor, "tokenizer") and getattr(processor.tokenizer, "padding_side", None) != "left":
            processor.tokenizer.padding_side = "left"
    except Exception:
        pass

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

    # Build JSON schema constraints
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

    clp = JsonSchemaParser(schema)
    prefix_allowed_tokens_fn = build_transformers_prefix_allowed_tokens_fn(
        processor.tokenizer, clp
    )

    # Prepare chat with image + question
    question = args.question.strip()
    with Image.open(args.image) as img:
        image = img.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": (
                    "You are a careful multimodal reasoner following the CoRGI protocol. "
                    "Given the image and the question, produce a JSON array of reasoning steps. "
                    f"Limit the number of steps to {args.max_steps}. "
                    "Each item: index (1-based int), statement (concise), needs_vision (boolean), reason (<= 20 words). "
                    "Return JSON only and stop exactly after the closing ']' of the array.\n"
                    f"Question: {question}"
                )},
            ],
        }
    ]
    chat_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    inputs = processor(
        text=[chat_prompt],
        images=[image],
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    # Generate with JSON-constrained logits processor
    outputs = model.generate(
        **inputs,
        prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )

    prompt_len = inputs.input_ids.shape[1]
    gen_tokens = outputs[:, prompt_len:]
    text = processor.batch_decode(gen_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    text = text.strip()

    print("--- Raw model output ---")
    print(text)
    print("------------------------")

    # Validate JSON
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        print(f"Not valid JSON: {exc}", file=sys.stderr)
        return 1
    if not isinstance(payload, list) or not payload:
        print("JSON is not a non-empty array; constraints may have failed.", file=sys.stderr)
        return 1
    first = payload[0]
    if not isinstance(first, dict) or "index" not in first or "statement" not in first or "needs_vision" not in first:
        print("JSON schema fields missing in first item.", file=sys.stderr)
        return 1

    print("OK: lm-format-enforcer produced valid structured JSON for reasoning steps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


