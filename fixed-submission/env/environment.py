"""
env/environment.py — CrowdOpsEnv: Full OpenEnv-compliant environment.

Three tasks:
  sentiment-labeling    (Easy)   — 6 items
  topic-classification  (Medium) — 8 items
  spam-detection        (Hard)   — 10 items
"""
from __future__ import annotations

import uuid
from typing import Optional

from env.dataset import get_task_items
from env.graders import grade_single, grade_all
from models import (
    ActionType,
    CrowdOpsAction,
    CrowdOpsObservation,
    EnvState,
    StepResult,
    TextItem,
)

# ─── Task metadata ────────────────────────────────────────────────────────────

TASK_INSTRUCTIONS = {
    "sentiment-labeling": (
        "Label each text snippet with its sentiment.\n"
        "1. Use action_type='read' + item_id to read a snippet.\n"
        "2. Use action_type='label' + label.sentiment = positive|negative|neutral.\n"
        "3. Use action_type='done' when finished.\n"
        "Tip: set confidence between 0.0 and 1.0 to reflect how sure you are."
    ),
    "topic-classification": (
        "Classify each snippet into one topic category.\n"
        "1. Use action_type='read' + item_id to read a snippet.\n"
        "2. Use action_type='label' + label.topic = sports|technology|politics|health|entertainment|other.\n"
        "3. Use action_type='done' when finished."
    ),
    "spam-detection": (
        "Decide whether each message is spam or not.\n"
        "1. Use action_type='read' + item_id to read a message.\n"
        "2. Use action_type='label' + label.spam = spam|not_spam.\n"
        "3. Use action_type='skip' + item_id if genuinely unsure.\n"
        "4. Use action_type='done' when finished."
    ),
}

MAX_STEPS = {
    "sentiment-labeling":   20,
    "topic-classification": 25,
    "spam-detection":       30,
}

VALID_TASKS = list(TASK_INSTRUCTIONS.keys())


class CrowdOpsEnv:
    """OpenEnv-compliant crowd-sourced data labeling environment."""

    def __init__(self, task_id: str = "sentiment-labeling"):
        if task_id not in VALID_TASKS:
            raise ValueError(
                f"Unknown task_id '{task_id}'. Choose from: {VALID_TASKS}"
            )
        self._task_id = task_id
        self._state: Optional[EnvState] = None

    # ─── OpenEnv API ──────────────────────────────────────────────────────────

    def reset(self) -> StepResult:
        """Reset to initial state. Returns the first observation."""
        raw = get_task_items(self._task_id)
        items = [
            TextItem(
                id=r["id"],
                text=r["text"],
                preview=r["text"][:80] + ("..." if len(r["text"]) > 80 else ""),
                task_type=r["task_type"],
            )
            for r in raw
        ]
        self._state = EnvState(
            task_id=self._task_id,
            step=0,
            items=items,
            agent_labels={},
            skipped_ids=[],
            cumulative_reward=0.0,
            done=False,
            episode_id=str(uuid.uuid4())[:8],
        )
        obs = self._build_obs()
        return StepResult(
            observation=obs,
            reward=0.0,
            done=False,
            info={"episode_id": self._state.episode_id},
        )

    def step(self, action: CrowdOpsAction) -> StepResult:
        """Execute one action. Returns (observation, reward, done, info)."""
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        if self._state.done:
            raise RuntimeError("Episode finished. Call reset() to start again.")

        self._state.step += 1
        reward = 0.0
        feedback = ""
        info = {"step": self._state.step}
        active_id: Optional[str] = None

        # ── READ ─────────────────────────────────────────────────────────────
        if action.action_type == ActionType.READ:
            item = self._find(action.item_id)
            if item is None:
                feedback = f"Error: item_id '{action.item_id}' not found."
                reward = -0.01
            else:
                active_id = item.id
                feedback = f"Reading item {item.id}: \"{item.preview}\""
                reward = 0.0

        # ── LABEL ─────────────────────────────────────────────────────────────
        elif action.action_type == ActionType.LABEL:
            if action.label is None:
                feedback = "Error: label payload required."
                reward = -0.01
            else:
                lbl = action.label
                item = self._find(lbl.item_id)
                if item is None:
                    feedback = f"Error: item_id '{lbl.item_id}' not found."
                    reward = -0.01
                else:
                    step_score = grade_single(self._task_id, lbl)
                    # Store as plain dict so EnvState serialises cleanly to JSON
                    self._state.agent_labels[lbl.item_id] = lbl.model_dump()
                    reward = step_score
                    result_word = "Correct ✓" if step_score > 0 else "Incorrect ✗"
                    feedback = (
                        f"Labeled {lbl.item_id} — {result_word} "
                        f"(step reward: {step_score:+.2f})"
                    )
                    info["step_score"] = step_score

        # ── SKIP ──────────────────────────────────────────────────────────────
        elif action.action_type == ActionType.SKIP:
            item = self._find(action.item_id)
            if item is None:
                feedback = f"Error: item_id '{action.item_id}' not found."
                reward = -0.01
            elif action.item_id in self._state.skipped_ids:
                feedback = f"Item {action.item_id} already skipped."
                reward = -0.01
            else:
                self._state.skipped_ids.append(action.item_id)
                feedback = f"Skipped item {action.item_id}."
                reward = -0.02  # small penalty for skipping

        # ── DONE ──────────────────────────────────────────────────────────────
        elif action.action_type == ActionType.DONE:
            final = grade_all(self._task_id, self._state.agent_labels)
            reward = 0.0          # incremental rewards already given
            self._state.done = True
            feedback = f"Episode complete. Final score: {final:.2f}"
            info["final_score"] = final

        # ─────────────────────────────────────────────────────────────────────
        self._state.cumulative_reward = round(
            min(self._state.cumulative_reward + reward, 1.0), 4
        )

        # Auto-terminate at max steps
        if self._state.step >= MAX_STEPS[self._task_id]:
            self._state.done = True
            feedback += f" [Max steps {MAX_STEPS[self._task_id]} reached]"

        obs = self._build_obs(active_id=active_id)
        obs.feedback = feedback

        return StepResult(
            observation=obs,
            reward=round(reward, 4),
            done=self._state.done,
            info=info,
        )

    def state(self) -> EnvState:
        """Return raw environment state."""
        if self._state is None:
            raise RuntimeError("Call reset() before state().")
        return self._state

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _find(self, item_id: Optional[str]) -> Optional[TextItem]:
        if not item_id or not self._state:
            return None
        for item in self._state.items:
            if item.id == item_id:
                return item
        return None

    def _build_obs(self, active_id: Optional[str] = None) -> CrowdOpsObservation:
        assert self._state is not None
        active = self._find(active_id)
        return CrowdOpsObservation(
            items=self._state.items,
            active_item=active,
            labeled_ids=list(self._state.agent_labels.keys()),
            skipped_ids=list(self._state.skipped_ids),
            step_number=self._state.step,
            task_id=self._task_id,
            instructions=TASK_INSTRUCTIONS[self._task_id],
        )