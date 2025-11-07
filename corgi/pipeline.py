from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol

import time

from PIL import Image

from .types import (
    GroundedEvidence,
    PromptLog,
    ReasoningStep,
    StageTiming,
    SynthesisResult,
    evidences_to_serializable,
    prompt_logs_to_serializable,
    stage_timings_to_serializable,
    steps_to_serializable,
)


class SupportsQwenClient(Protocol):
    """Protocol describing the methods required from a Qwen3-VL client."""

    def structured_reasoning(self, image: Image.Image, question: str, max_steps: int) -> List[ReasoningStep]:
        ...

    def extract_step_evidence(
        self,
        image: Image.Image,
        question: str,
        step: ReasoningStep,
        max_regions: int,
    ) -> List[GroundedEvidence]:
        ...

    def synthesize_answer(
        self,
        image: Image.Image,
        question: str,
        steps: List[ReasoningStep],
        evidences: List[GroundedEvidence],
    ) -> str:
        ...

    def synthesize_answer_structured(
        self,
        image: Image.Image,
        question: str,
        steps: List[ReasoningStep],
        evidences: List[GroundedEvidence],
    ) -> SynthesisResult:
        ...

    def reset_logs(self) -> None:
        ...

    reasoning_log: Optional[PromptLog]
    grounding_logs: List[PromptLog]
    answer_log: Optional[PromptLog]


@dataclass(frozen=True)
class PipelineResult:
    """Aggregated output of the CoRGI pipeline."""

    question: str
    steps: List[ReasoningStep]
    evidence: List[GroundedEvidence]
    answer: str
    final_rationale: Optional[str] = None
    final_evidence_indices: List[int] = field(default_factory=list)
    reasoning_log: Optional[PromptLog] = None
    grounding_logs: List[PromptLog] = field(default_factory=list)
    answer_log: Optional[PromptLog] = None
    timings: List[StageTiming] = field(default_factory=list)
    total_duration_ms: float = 0.0

    def to_json(self) -> dict:
        payload = {
            "question": self.question,
            "steps": steps_to_serializable(self.steps),
            "evidence": evidences_to_serializable(self.evidence),
            "answer": self.answer,
            "final_rationale": self.final_rationale,
            "final_evidence_indices": list(self.final_evidence_indices),
            "total_duration_ms": self.total_duration_ms,
        }
        reasoning_entries = (
            prompt_logs_to_serializable([self.reasoning_log]) if self.reasoning_log else []
        )
        if reasoning_entries:
            payload["reasoning_log"] = reasoning_entries[0]

        payload["grounding_logs"] = prompt_logs_to_serializable(self.grounding_logs)
        payload["timings"] = stage_timings_to_serializable(self.timings)

        answer_entries = prompt_logs_to_serializable([self.answer_log]) if self.answer_log else []
        if answer_entries:
            payload["answer_log"] = answer_entries[0]

        return payload


class CoRGIPipeline:
    """Orchestrates the CoRGI reasoning pipeline using a Qwen3-VL client."""

    def __init__(self, vlm_client: SupportsQwenClient):
        if vlm_client is None:
            raise ValueError("A Qwen3-VL client instance must be provided.")
        self._vlm = vlm_client

    def run(
        self,
        image: Image.Image,
        question: str,
        max_steps: int = 6,
        max_regions: int = 1,
    ) -> PipelineResult:
        self._vlm.reset_logs()
        timings: List[StageTiming] = []
        total_start = time.monotonic()

        effective_max_regions = min(max_regions, 1)

        reasoning_start = time.monotonic()
        steps = self._vlm.structured_reasoning(image=image, question=question, max_steps=max_steps)
        reasoning_duration = (time.monotonic() - reasoning_start) * 1000.0
        timings.append(StageTiming(name="structured_reasoning", duration_ms=reasoning_duration))

        evidences: List[GroundedEvidence] = []
        roi_start = time.monotonic()
        per_step_map = getattr(self._vlm, "extract_all_step_evidence", None)
        if callable(per_step_map):
            ev_map = self._vlm.extract_all_step_evidence(
                image=image,
                question=question,
                steps=steps,
                max_regions=effective_max_regions,
            )
            # Preserve original step order; cap per step
            for step in steps:
                step_evs = (ev_map or {}).get(step.index, [])
                if step_evs:
                    evidences.extend(step_evs[:effective_max_regions])
        roi_duration = (time.monotonic() - roi_start) * 1000.0
        timings.append(StageTiming(name="roi_batch", duration_ms=roi_duration))
        # Synthesize structured answer
        answer_start = time.monotonic()
        synth = self._vlm.synthesize_answer_structured(
            image=image,
            question=question,
            steps=steps,
            evidences=evidences,
        )
        answer_duration = (time.monotonic() - answer_start) * 1000.0
        timings.append(StageTiming(name="answer_synthesis", duration_ms=answer_duration))
        # Map support bboxes to evidence indices via IoU matching
        support_indices: List[int] = _match_support_to_evidence(synth.support_bboxes, evidences, iou_threshold=0.5)
        if not support_indices and evidences:
            # Fallback: choose up to 2 most confident evidences
            ranked = sorted(
                enumerate(evidences),
                key=lambda kv: (kv[1].confidence if kv[1].confidence is not None else 0.0),
                reverse=True,
            )
            support_indices = [idx for idx, _ in ranked[:2]]
        total_duration = (time.monotonic() - total_start) * 1000.0
        timings.append(StageTiming(name="total_pipeline", duration_ms=total_duration))
        return PipelineResult(
            question=question,
            steps=steps,
            evidence=evidences,
            answer=synth.answer,
            final_rationale=synth.rationale,
            final_evidence_indices=support_indices,
            reasoning_log=self._vlm.reasoning_log,
            grounding_logs=list(self._vlm.grounding_logs),
            answer_log=self._vlm.answer_log,
            timings=timings,
            total_duration_ms=total_duration,
        )


def _compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _match_support_to_evidence(
    support_bboxes: List[tuple[float, float, float, float]],
    evidences: List[GroundedEvidence],
    *,
    iou_threshold: float = 0.5,
) -> List[int]:
    if not support_bboxes or not evidences:
        return []
    chosen: List[int] = []
    used: set[int] = set()
    for supp in support_bboxes:
        best_idx = -1
        best_iou = 0.0
        for idx, ev in enumerate(evidences):
            if idx in used:
                continue
            iou = _compute_iou(supp, ev.bbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            chosen.append(best_idx)
            used.add(best_idx)
    return chosen


__all__ = ["CoRGIPipeline", "PipelineResult"]
