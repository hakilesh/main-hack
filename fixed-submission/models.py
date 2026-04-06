"""
models.py — Typed Pydantic models for Crowd-Ops Data Labeling OpenEnv.
"""
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─── Enums ────────────────────────────────────────────────────────────────────

class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL  = "neutral"

class TopicLabel(str, Enum):
    SPORTS        = "sports"
    TECHNOLOGY    = "technology"
    POLITICS      = "politics"
    HEALTH        = "health"
    ENTERTAINMENT = "entertainment"
    OTHER         = "other"

class SpamLabel(str, Enum):
    SPAM     = "spam"
    NOT_SPAM = "not_spam"

class ActionType(str, Enum):
    READ  = "read"
    LABEL = "label"
    SKIP  = "skip"
    DONE  = "done"


# ─── Task Item ────────────────────────────────────────────────────────────────

class TextItem(BaseModel):
    id: str
    text: str
    preview: str    # first 80 chars shown in inbox
    task_type: str  # "sentiment" | "topic" | "spam"


# ─── Label Payload ────────────────────────────────────────────────────────────

class LabelPayload(BaseModel):
    item_id:    str
    sentiment:  Optional[SentimentLabel] = None
    topic:      Optional[TopicLabel]     = None
    spam:       Optional[SpamLabel]      = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


# ─── Action ───────────────────────────────────────────────────────────────────

class CrowdOpsAction(BaseModel):
    action_type: ActionType
    item_id:     Optional[str]          = None
    label:       Optional[LabelPayload] = None


# ─── Observation ──────────────────────────────────────────────────────────────

class CrowdOpsObservation(BaseModel):
    items:        List[TextItem]
    active_item:  Optional[TextItem] = None
    labeled_ids:  List[str]          = Field(default_factory=list)
    skipped_ids:  List[str]          = Field(default_factory=list)
    step_number:  int                = 0
    task_id:      str                = ""
    instructions: str                = ""
    feedback:     Optional[str]      = None


# ─── Step Result (returned by /reset and /step) ───────────────────────────────

class StepResult(BaseModel):
    observation: CrowdOpsObservation
    reward:      float
    done:        bool
    info:        Dict[str, Any] = Field(default_factory=dict)


# ─── Environment State (returned by /state) ───────────────────────────────────

class EnvState(BaseModel):
    task_id:           str
    step:              int
    items:             List[TextItem]
    # Dict[str, Any] so LabelPayload values serialize cleanly to JSON
    agent_labels:      Dict[str, Any] = Field(default_factory=dict)
    skipped_ids:       List[str]      = Field(default_factory=list)
    cumulative_reward: float          = 0.0
    done:              bool           = False
    episode_id:        str            = ""
