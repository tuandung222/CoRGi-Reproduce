from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import logging
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    import spaces  # type: ignore
except ImportError:  # pragma: no cover - only available on HF Spaces
    spaces = None  # type: ignore

from .parsers import parse_answer_synthesis, parse_roi_evidence, parse_structured_reasoning
from .types import GroundedEvidence, PromptLog, ReasoningStep, SynthesisResult


DEFAULT_REASONING_PROMPT = (
    "You are a careful multimodal reasoner following the CoRGI protocol. "
    "Given the question and the image, produce a JSON array of reasoning steps. "
    "Each item must contain the keys: index (1-based integer), statement (concise sentence), "
    "needs_vision (boolean true if the statement requires visual verification), and reason "
    "(short phrase explaining why visual verification is or is not required). "
    "Limit the number of steps to {max_steps}. Respond with JSON only; start the reply with '[' and end with ']'. "
    "Do not add any commentary or prose outside of the JSON."
)

DEFAULT_GROUNDING_PROMPT = (
    "You are validating the following reasoning step:\n"
    "{step_statement}\n"
    "Return a JSON array with up to {max_regions} region candidates that help verify the step. "
    "Each object must include: step (integer), bbox (list of four numbers x1,y1,x2,y2, "
    "either normalized 0-1 or scaled 0-1000), description (short textual evidence), "
    "and confidence (0-1). Use [] if no relevant region exists. "
    "Respond with JSON only; do not include explanations outside the JSON array."
)

DEFAULT_ANSWER_PROMPT_JSON = (
    "You are finalizing the answer using verified evidence. "
    "Return ONLY a JSON object with keys: answer (string), rationale (string, at most two sentences), "
    "and support (array of bounding boxes, where each bbox is [x1,y1,x2,y2] either normalized 0-1 or 0-1000).\n"
    "Question: {question}\n"
    "Structured reasoning steps:\n"
    "{steps}\n"
    "Verified evidence items:\n"
    "{evidence}\n"
    "Do not include any extra text outside the JSON object."
)


def _format_steps_for_prompt(steps: List[ReasoningStep]) -> str:
    return "\n".join(
        f"{step.index}. {step.statement} (needs vision: {step.needs_vision})"
        for step in steps
    )


def _format_evidence_for_prompt(evidences: List[GroundedEvidence]) -> str:
    if not evidences:
        return "No evidence collected."
    lines = []
    for ev in evidences:
        desc = ev.description or "No description"
        bbox = ", ".join(f"{coord:.2f}" for coord in ev.bbox)
        conf = f"{ev.confidence:.2f}" if ev.confidence is not None else "n/a"
        lines.append(f"Step {ev.step_index}: bbox=({bbox}), conf={conf}, desc={desc}")
    return "\n".join(lines)


def _strip_think_content(text: str) -> str:
    if not text:
        return ""
    cleaned = text
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    cleaned = cleaned.replace("<think>", "")
    return cleaned.strip()


def _build_reasoning_json_schema(max_steps: int) -> dict:
    return {
        "type": "array",
        "maxItems": max_steps,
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


_MODEL_CACHE: dict[str, AutoModelForImageTextToText] = {}
_PROCESSOR_CACHE: dict[str, AutoProcessor] = {}
logger = logging.getLogger("corgi.qwen_client")


def _gpu_decorator(duration: int = 120):
    if spaces is None:
        return lambda fn: fn
    return spaces.GPU(duration=duration)


def _ensure_cuda(model: AutoModelForImageTextToText) -> AutoModelForImageTextToText:
    if torch.cuda.is_available():
        target_device = torch.device("cuda")
        current_device = next(model.parameters()).device
        if current_device.type != target_device.type:
            model.to(target_device)
    return model


def _load_backend(
    model_id: str,
    *,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    attn_implementation: Optional[str] = None,
) -> tuple[AutoModelForImageTextToText, AutoProcessor]:
    if model_id not in _MODEL_CACHE:
        if torch.cuda.is_available():
            try:
                torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
            except Exception:
                pass
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        base_kwargs = {
            "dtype": dtype,
            "device_map": "auto",
        }

        quantization_config = None
        if load_in_4bit or load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                if load_in_4bit:
                    quantization_config = BitsAndBytesConfig(load_in_4bit=True)
                elif load_in_8bit:
                    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            except Exception:
                logger.warning("bitsandbytes not available; proceeding without quantization for %s", model_id)

        try:
            if attn_implementation is not None:
                try:
                    model = AutoModelForImageTextToText.from_pretrained(
                        model_id,
                        attn_implementation=attn_implementation,  # type: ignore[arg-type]
                        quantization_config=quantization_config,
                        **base_kwargs,
                    )
                except TypeError:
                    model = AutoModelForImageTextToText.from_pretrained(
                        model_id,
                        quantization_config=quantization_config,
                        **base_kwargs,
                    )
            else:
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    quantization_config=quantization_config,
                    **base_kwargs,
                )
        except Exception as exc:
            raise RuntimeError(f"Unable to load model {model_id}") from exc

        model = _ensure_cuda(model).eval()
        processor = AutoProcessor.from_pretrained(model_id)
        _MODEL_CACHE[model_id] = model
        _PROCESSOR_CACHE[model_id] = processor
    return _MODEL_CACHE[model_id], _PROCESSOR_CACHE[model_id]


@dataclass
class QwenGenerationConfig:
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    max_new_tokens: int = 512
    temperature: float | None = None
    do_sample: bool = False
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"


class Qwen3VLClient:
    """Wrapper around transformers Qwen3-VL chat API for CoRGI pipeline."""

    def __init__(
        self,
        config: Optional[QwenGenerationConfig] = None,
    ) -> None:
        self.config = config or QwenGenerationConfig()
        self._model, self._processor = _load_backend(
            self.config.model_id,
            load_in_4bit=self.config.load_in_4bit,
            load_in_8bit=self.config.load_in_8bit,
            attn_implementation=self.config.attn_implementation,
        )
        self.reset_logs()

    def reset_logs(self) -> None:
        self._reasoning_log: Optional[PromptLog] = None
        self._grounding_logs: List[PromptLog] = []
        self._answer_log: Optional[PromptLog] = None

    @property
    def reasoning_log(self) -> Optional[PromptLog]:
        return self._reasoning_log

    @property
    def grounding_logs(self) -> List[PromptLog]:
        return list(self._grounding_logs)

    @property
    def answer_log(self) -> Optional[PromptLog]:
        return self._answer_log

    @_gpu_decorator()
    def _chat(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], List[int]]] = None,
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_prompt = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        try:
            tok = getattr(self._processor, "tokenizer", None)
            if tok is not None and getattr(tok, "padding_side", None) != "left":
                tok.padding_side = "left"
        except Exception:
            pass
        inputs = self._processor(
            text=[chat_prompt],
            images=[image],
            return_tensors="pt",
        ).to(self._model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "do_sample": self.config.do_sample,
        }
        if self.config.do_sample and self.config.temperature is not None:
            gen_kwargs["temperature"] = self.config.temperature
        if prefix_allowed_tokens_fn is not None:
            gen_kwargs["prefix_allowed_tokens_fn"] = prefix_allowed_tokens_fn
        output_ids = self._model.generate(**inputs, **gen_kwargs)
        prompt_length = inputs.input_ids.shape[1]
        generated_tokens = output_ids[:, prompt_length:]
        response = self._processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return response.strip()

    @_gpu_decorator()
    def _chat_many(
        self,
        image: Image.Image,
        prompts: List[str],
        max_new_tokens: Optional[int] = None,
    ) -> List[str]:
        if not prompts:
            return []
        messages_list = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": p},
                ],
            }
            for p in prompts
        ]
        chat_prompts = [
            # Each conversation must be a list of messages for the chat template
            self._processor.apply_chat_template([m], add_generation_prompt=True, tokenize=False)
            for m in messages_list
        ]
        try:
            tok = getattr(self._processor, "tokenizer", None)
            if tok is not None and getattr(tok, "padding_side", None) != "left":
                tok.padding_side = "left"
        except Exception:
            pass
        inputs = self._processor(
            text=chat_prompts,
            images=[image] * len(chat_prompts),
            return_tensors="pt",
            padding=True,
        ).to(self._model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "do_sample": self.config.do_sample,
        }
        if self.config.do_sample and self.config.temperature is not None:
            gen_kwargs["temperature"] = self.config.temperature
        output_ids = self._model.generate(**inputs, **gen_kwargs)
        # Determine per-sample prompt lengths via attention mask
        attn_mask = inputs.get("attention_mask")
        if attn_mask is None:
            # Fallback: treat all prompts as same length
            input_lengths = [inputs.input_ids.shape[1]] * inputs.input_ids.shape[0]
        else:
            input_lengths = attn_mask.sum(dim=1).tolist()
        responses: List[str] = []
        for i in range(output_ids.shape[0]):
            start = int(input_lengths[i])
            seq = output_ids[i, start:]
            if seq.numel() == 0:
                responses.append("")
                continue
            text = self._processor.batch_decode(
                seq.unsqueeze(0),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            responses.append(text.strip())
        return responses

    def structured_reasoning(self, image: Image.Image, question: str, max_steps: int) -> List[ReasoningStep]:
        prompt = DEFAULT_REASONING_PROMPT.format(max_steps=max_steps) + f"\nQuestion: {question}"
        # Try JSON-constrained decoding via lm-format-enforcer; fallback to normal decode
        prefix_fn = None
        try:
            from lmformatenforcer import JsonSchemaParser  # type: ignore
            from lmformatenforcer.integrations.transformers import (  # type: ignore
                build_transformers_prefix_allowed_tokens_fn,
            )
            schema = _build_reasoning_json_schema(max_steps)
            parser = JsonSchemaParser(schema)
            tokenizer = getattr(self._processor, "tokenizer", None)
            if tokenizer is not None:
                prefix_fn = build_transformers_prefix_allowed_tokens_fn(tokenizer, parser)
        except Exception:
            prefix_fn = None

        response = self._chat(
            image=image,
            prompt=prompt,
            max_new_tokens=self.config.max_new_tokens,
            prefix_allowed_tokens_fn=prefix_fn,
        )
        self._reasoning_log = PromptLog(prompt=prompt, response=response, stage="reasoning")
        return parse_structured_reasoning(response, max_steps=max_steps)

    def extract_step_evidence(
        self,
        image: Image.Image,
        question: str,
        step: ReasoningStep,
        max_regions: int,
    ) -> List[GroundedEvidence]:
        prompt = DEFAULT_GROUNDING_PROMPT.format(
            step_statement=step.statement,
            max_regions=max_regions,
        )
        response = self._chat(image=image, prompt=prompt, max_new_tokens=256)
        evidences = parse_roi_evidence(response, default_step_index=step.index)
        self._grounding_logs.append(
            PromptLog(prompt=prompt, response=response, step_index=step.index, stage="grounding")
        )
        return evidences[:max_regions]

    def extract_all_step_evidence(
        self,
        image: Image.Image,
        question: str,
        steps: List[ReasoningStep],
        max_regions: int,
    ) -> dict[int, List[GroundedEvidence]]:
        """Batch ROI extraction across all steps that need vision.

        Returns a mapping from step_index to a (possibly empty) list of evidences.
        """
        vision_steps = [s for s in steps if s.needs_vision]
        if not vision_steps:
            return {}
        prompts = [
            DEFAULT_GROUNDING_PROMPT.format(step_statement=s.statement, max_regions=max_regions)
            for s in vision_steps
        ]
        responses = self._chat_many(image=image, prompts=prompts, max_new_tokens=256)
        per_step: dict[int, List[GroundedEvidence]] = {}
        for s, resp, prm in zip(vision_steps, responses, prompts):
            try:
                evs = parse_roi_evidence(resp, default_step_index=s.index)
            except Exception:
                evs = []
            evs = evs[:max_regions]
            per_step[s.index] = evs
            self._grounding_logs.append(
                PromptLog(prompt=prm, response=resp, step_index=s.index, stage="grounding")
            )
        return per_step

    def synthesize_answer(
        self,
        image: Image.Image,
        question: str,
        steps: List[ReasoningStep],
        evidences: List[GroundedEvidence],
    ) -> str:
        result = self.synthesize_answer_structured(
            image=image,
            question=question,
            steps=steps,
            evidences=evidences,
        )
        return result.answer

    def synthesize_answer_structured(
        self,
        image: Image.Image,
        question: str,
        steps: List[ReasoningStep],
        evidences: List[GroundedEvidence],
    ) -> SynthesisResult:
        prompt = DEFAULT_ANSWER_PROMPT_JSON.format(
            question=question,
            steps=_format_steps_for_prompt(steps),
            evidence=_format_evidence_for_prompt(evidences),
        )
        response = self._chat(image=image, prompt=prompt, max_new_tokens=256)
        self._answer_log = PromptLog(prompt=prompt, response=response, stage="synthesis")
        return parse_answer_synthesis(response)


__all__ = ["Qwen3VLClient", "QwenGenerationConfig"]
