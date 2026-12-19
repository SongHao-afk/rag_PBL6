"""Structured evidence contract (``upig-evidence-v2``) shared by XAI, Evidence-to-Query, RAG and the LLM.

Three evidence categories are kept strictly apart:

* ``model_attribution`` -- what influenced U-PIG's phishing logit (IG, Grad-CAM, Shapley, ablation).
  Units are phishing-logit; sign gives the direction. Not ground truth, not causal proof.
* ``observed``          -- deterministic facts parsed from the URL/HTML/crawl (e.g. a form posts to
  another registered domain). True or false independently of the model.
* ``external_verification`` -- brand KB, reputation feeds (filled by the pipeline, not by XAI).

Both supporting and contradicting evidence are always kept (``supports_prediction``) to avoid
confirmation bias in the downstream explanation.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Direction = Literal["phishing", "benign", "neutral"]
Category = Literal["model_attribution", "observed", "external_verification"]
SCHEMA_VERSION = "upig-evidence-v2"
EPS = 1e-7


def direction_of(score: float, eps: float = EPS) -> Direction:
    return "phishing" if score > eps else "benign" if score < -eps else "neutral"


class EvidenceItem(BaseModel):
    evidence_id: str
    category: Category = "model_attribution"
    modality: str                         # url_host | url_path | url_numeric | html_bytes | html_struct | image | graph
    node: str | None = None               # HOST | PATH | HTML | IMAGE | None (graph-level)
    method: str                           # integrated_gradients | signed_grad_cam | exact_node_shapley | ...
    feature: str                          # feature name or a readable location label
    location: dict[str, Any] = Field(default_factory=dict)
    observed_value: Any = None
    score: float = 0.0
    units: str = "phishing_logit"
    direction: Direction = "neutral"
    supports_prediction: bool | None = None
    baseline: str | None = None
    rank: int | None = None               # rank by |score| within (method, modality)
    quality_ok: bool = True
    untrusted_text: bool = False          # location/observed_value contains webpage-derived text
    note: str = ""


class Observation(BaseModel):
    observation_id: str
    category: Literal["observed"] = "observed"
    source: Literal["url_parse", "html_dom", "crawl", "screenshot"]
    key: str
    value: Any
    description: str = ""
    untrusted_text: bool = False


class EvidenceBundle(BaseModel):
    schema_version: str = SCHEMA_VERSION
    case_id: str
    created_at: str
    model: dict[str, Any]
    prediction: dict[str, Any]
    modality_availability: dict[str, Any]
    evidence: list[EvidenceItem] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    graph: dict[str, Any] = Field(default_factory=dict)
    visual: dict[str, Any] | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    page_signals: dict[str, Any] = Field(default_factory=dict, exclude=False)

    # ---------------------------------------------------------------- helpers
    def by_id(self) -> dict[str, EvidenceItem]:
        return {e.evidence_id: e for e in self.evidence}

    def observation(self, key: str) -> Observation | None:
        return next((o for o in self.observations if o.key == key), None)

    def items(self, *, method: str | None = None, modality: str | None = None,
              direction: Direction | None = None) -> list[EvidenceItem]:
        out = [e for e in self.evidence
               if (method is None or e.method == method)
               and (modality is None or e.modality == modality)
               and (direction is None or e.direction == direction)]
        return sorted(out, key=lambda e: abs(e.score), reverse=True)

    def top(self, k: int = 5, *, supports: bool | None = None, methods: tuple[str, ...] | None = None) -> list[EvidenceItem]:
        out = [e for e in self.evidence if e.category == "model_attribution"
               and (methods is None or e.method in methods)
               and (supports is None or e.supports_prediction is supports)
               and e.quality_ok]
        return sorted(out, key=lambda e: abs(e.score), reverse=True)[:k]
