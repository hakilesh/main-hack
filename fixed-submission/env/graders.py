"""
env/graders.py — Deterministic graders for all 3 crowd-ops tasks.
All scores are in [0.0, 1.0].
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional
from models import LabelPayload

# Ground truth maps
SENTIMENT_GT: Dict[str, str] = {
    "s001": "positive",
    "s002": "negative",
    "s003": "neutral",
    "s004": "negative",
    "s005": "positive",
    "s006": "neutral",
}

TOPIC_GT: Dict[str, str] = {
    "t001": "sports",
    "t002": "technology",
    "t003": "politics",
    "t004": "health",
    "t005": "entertainment",
    "t006": "other",
    "t007": "sports",
    "t008": "health",
}

SPAM_GT: Dict[str, str] = {
    "sp001": "spam",
    "sp002": "not_spam",
    "sp003": "spam",
    "sp004": "not_spam",
    "sp005": "spam",
    "sp006": "not_spam",
    "sp007": "spam",
    "sp008": "not_spam",
    "sp009": "spam",
    "sp010": "not_spam",
}

GT_MAP: Dict[str, Dict[str, str]] = {
    "sentiment-labeling":   SENTIMENT_GT,
    "topic-classification": TOPIC_GT,
    "spam-detection":       SPAM_GT,
}

TOTAL_ITEMS: Dict[str, int] = {
    "sentiment-labeling":   len(SENTIMENT_GT),
    "topic-classification": len(TOPIC_GT),
    "spam-detection":       len(SPAM_GT),
}


def _get_agent_value(label: LabelPayload, task_id: str) -> Optional[str]:
    """Extract the relevant label field for the task."""
    if task_id == "sentiment-labeling":
        return label.sentiment.value if label.sentiment else None
    elif task_id == "topic-classification":
        return label.topic.value if label.topic else None
    elif task_id == "spam-detection":
        return label.spam.value if label.spam else None
    return None


def grade_single(task_id: str, label: LabelPayload) -> float:
    """
    Score a single label immediately (for incremental reward).
    Returns 1.0 if correct, 0.0 if wrong, -0.1 if label field missing.
    Scaled by confidence: reward = correctness * confidence.
    """
    gt = GT_MAP.get(task_id, {})
    truth = gt.get(label.item_id)
    if truth is None:
        return 0.0

    agent_val = _get_agent_value(label, task_id)
    if agent_val is None:
        return -0.05  # penalty for submitting wrong field

    correct = agent_val == truth
    # Reward: correct → confidence, wrong → -0.1 * confidence (penalize overconfident errors)
    if correct:
        return round(label.confidence, 4)
    else:
        return round(-0.1 * label.confidence, 4)


def grade_all(task_id: str, agent_labels: Dict[str, Any]) -> float:
    """
    Final episode score.
    = (correct_labels / total_items) with a coverage bonus.
    Coverage bonus: +0.1 if agent labeled >= 80% of items.
    Score is clamped to [0.0, 1.0].
    Labels may be LabelPayload objects OR plain dicts (from model_dump).
    """
    gt = GT_MAP.get(task_id, {})
    total = TOTAL_ITEMS.get(task_id, 1)

    if not agent_labels:
        return 0.0

    correct = 0
    for item_id, label in agent_labels.items():
        truth = gt.get(item_id)
        if truth is None:
            continue
        # Support both LabelPayload objects and plain dicts
        if isinstance(label, dict):
            label = LabelPayload(**label)
        agent_val = _get_agent_value(label, task_id)
        if agent_val == truth:
            correct += 1

    accuracy = correct / total
    coverage = len(agent_labels) / total
    coverage_bonus = 0.1 if (coverage >= 0.8 and accuracy > 0.0) else 0.0

    final = accuracy + coverage_bonus
    return round(min(max(final, 0.0), 1.0), 4)