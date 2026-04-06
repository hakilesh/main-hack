"""
inference.py — Baseline inference script for Crowd-Ops Data Labeling OpenEnv.
=============================================================================
Required environment variables:
    API_BASE_URL   LLM API endpoint
    MODEL_NAME     Model identifier
    HF_TOKEN       Hugging Face / API key

stdout FORMAT (strictly followed):
    [START] task=<task> env=<benchmark> model=<model>
    [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> rewards=<r1,r2,...>
"""

import json
import os
import textwrap
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ─── Config ───────────────────────────────────────────────────────────────────

AAPI_KEY      = os.getenv("HF_TOKEN")
API_BASE_URL = os.getenv("API_BASE_URL", "<your-active-model-endpoint>")
MODEL_NAME   = os.getenv("MODEL_NAME",   "<your-active-model-name>")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")
BENCHMARK              = "crowd-ops"
SUCCESS_SCORE_THRESHOLD = 0.4

TASKS = [
    "sentiment-labeling",
    "topic-classification",
    "spam-detection",
]

MAX_STEPS = {
    "sentiment-labeling":   14,
    "topic-classification": 18,
    "spam-detection":       22,
}

# ─── Logging helpers ──────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int, action: str, reward: float, done: bool, error: Optional[str]
) -> None:
    error_val = error if error else "null"
    done_val  = str(done).lower()
    action_clean = action.replace("\n", " ")[:120]
    print(
        f"[STEP] step={step} action={action_clean} "
        f"reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}",
        flush=True,
    )


# ─── Environment client ───────────────────────────────────────────────────────

def env_reset(task_id: str) -> Dict[str, Any]:
    r = requests.post(
        f"{ENV_BASE_URL}/api/v1/reset",
        json={"task_id": task_id},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def env_step(action: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(
        f"{ENV_BASE_URL}/api/v1/step",
        json=action,
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


# ─── System prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are a precise data-labeling agent working on crowd-sourced text annotation tasks.

You interact with an environment using JSON actions. Output EXACTLY ONE JSON object per turn — nothing else.

Available actions:

  Read a text item:
    {"action_type": "read", "item_id": "<id>"}

  Label a sentiment item (task: sentiment-labeling):
    {"action_type": "label", "label": {"item_id": "<id>", "sentiment": "positive|negative|neutral", "confidence": 0.0-1.0}}

  Label a topic item (task: topic-classification):
    {"action_type": "label", "label": {"item_id": "<id>", "topic": "sports|technology|politics|health|entertainment|other", "confidence": 0.0-1.0}}

  Label a spam item (task: spam-detection):
    {"action_type": "label", "label": {"item_id": "<id>", "spam": "spam|not_spam", "confidence": 0.0-1.0}}

  Skip (only if genuinely unsure):
    {"action_type": "skip", "item_id": "<id>"}

  Finish episode:
    {"action_type": "done"}

Rules:
1. Output ONLY the raw JSON — no markdown fences, no explanation, no preamble.
2. Read each item before labeling it.
3. Label ALL items before calling done.
4. Be accurate — wrong labels give negative reward.
5. Set confidence honestly (0.5 = unsure, 1.0 = certain).
""").strip()


# ─── LLM agent ────────────────────────────────────────────────────────────────

def build_prompt(
    task_id: str,
    obs: Dict[str, Any],
    step: int,
    history: List[str],
) -> str:
    items      = obs.get("items", [])
    active     = obs.get("active_item")
    labeled    = obs.get("labeled_ids", [])
    skipped    = obs.get("skipped_ids", [])
    feedback   = obs.get("feedback", "")
    instructions = obs.get("instructions", "")

    # Build item list — mark what's done
    item_lines = []
    for it in items:
        status = "✓ labeled" if it["id"] in labeled else ("⊘ skipped" if it["id"] in skipped else "○ pending")
        item_lines.append(f"  [{it['id']}] {status} — {it['preview'][:70]}")
    items_str = "\n".join(item_lines)

    active_str = ""
    if active:
        active_str = (
            f"\n=== ACTIVE ITEM ===\n"
            f"ID:   {active['id']}\n"
            f"Text: {active['text']}\n"
            f"==================\n"
        )

    history_str = "\n".join(history[-5:]) if history else "None"

    return textwrap.dedent(f"""
Task:         {task_id}
Step:         {step}
Instructions: {instructions}

ITEMS ({len(labeled)}/{len(items)} labeled):
{items_str}
{active_str}
Last feedback: {feedback}
Recent actions:
{history_str}

Output your next action as a single JSON object.
""").strip()


def get_action(
    client: OpenAI,
    task_id: str,
    obs: Dict[str, Any],
    step: int,
    history: List[str],
) -> Dict[str, Any]:
    prompt = build_prompt(task_id, obs, step, history)
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.1,
            max_tokens=200,
            stream=False,
        )
        raw = (resp.choices[0].message.content or "").strip()
        # Strip markdown fences if model adds them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        print(f"[DEBUG] JSON parse error: {exc}", flush=True)
        return {"action_type": "done"}
    except Exception as exc:
        print(f"[DEBUG] LLM error: {exc}", flush=True)
        return {"action_type": "done"}


# ─── Episode runner ───────────────────────────────────────────────────────────

def run_episode(client: OpenAI, task_id: str) -> bool:
    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    rewards:     List[float] = []
    steps_taken: int         = 0
    success:     bool        = False
    history:     List[str]   = []

    try:
        result = env_reset(task_id)
        obs    = result["observation"]
        done   = result["done"]

        for step in range(1, MAX_STEPS[task_id] + 1):
            if done:
                break

            action     = get_action(client, task_id, obs, step, history)
            action_str = json.dumps(action)

            try:
                result = env_step(action)
                obs    = result["observation"]
                reward = float(result.get("reward", 0.0))
                done   = result["done"]
                error  = None
            except requests.HTTPError as exc:
                reward = 0.0
                done   = True
                error  = str(exc)[:80]

            rewards.append(reward)
            steps_taken = step
            feedback    = obs.get("feedback", "")

            log_step(
                step=step,
                action=action_str,
                reward=reward,
                done=done,
                error=error if "error" in locals() else None,
            )
            history.append(
                f"Step {step}: {action_str[:60]} → reward {reward:+.2f} | {feedback[:50]}"
            )

            if done:
                break

        success = sum(rewards) >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] Episode error: {exc}", flush=True)

    log_end(success=success, steps=steps_taken, rewards=rewards)
    return success


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    client  = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    task_id = os.getenv("CROWD_OPS_TASK", "")

    if task_id and task_id in TASKS:
        run_episode(client, task_id)
    else:
        for task in TASKS:
            run_episode(client, task)
            print("", flush=True)   # blank line between tasks


if __name__ == "__main__":
    main()