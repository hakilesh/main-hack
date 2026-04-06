"""
app.py — FastAPI HTTP server for Crowd-Ops OpenEnv.
Endpoints:
  GET  /health
  POST /reset              (OpenEnv standard — hit by validator)
  POST /api/v1/reset       (alias)
  POST /api/v1/step        body: CrowdOpsAction JSON
  GET  /api/v1/state
"""
import os
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from env.environment import CrowdOpsEnv, VALID_TASKS
from models import CrowdOpsAction, StepResult, EnvState

app = FastAPI(
    title="Crowd-Ops Data Labeling OpenEnv",
    description="OpenEnv environment for crowd-sourced text labeling tasks.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_env: Optional[CrowdOpsEnv] = None


# ─── Shared reset logic ───────────────────────────────────────────────────────

async def _do_reset(request: Request) -> StepResult:
    """Parse optional JSON body and reset the environment.
    Accepts empty body (defaults to sentinel-labeling) or {"task_id": "..."}
    """
    global _env
    task_id = "sentiment-labeling"
    try:
        body = await request.json()
        if isinstance(body, dict):
            task_id = body.get("task_id", task_id)
    except Exception:
        pass  # empty or non-JSON body is fine — use default task
    try:
        _env = CrowdOpsEnv(task_id=task_id)
        return _env.reset()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "tasks": VALID_TASKS}


@app.get("/")
async def root():
    return {
        "name": "Crowd-Ops Data Labeling OpenEnv",
        "version": "1.0.0",
        "tasks": VALID_TASKS,
        "endpoints": ["/health", "/reset", "/api/v1/reset", "/api/v1/step", "/api/v1/state"],
    }


# ── OpenEnv standard top-level /reset (this is what the validator calls) ──────
@app.post("/reset", response_model=StepResult)
async def reset_standard(request: Request):
    return await _do_reset(request)


# ── Versioned alias ────────────────────────────────────────────────────────────
@app.post("/api/v1/reset", response_model=StepResult)
async def reset_versioned(request: Request):
    return await _do_reset(request)


@app.post("/api/v1/step", response_model=StepResult)
async def step(action: CrowdOpsAction):
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    try:
        return _env.step(action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/state", response_model=EnvState)
async def state():
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    return _env.state()


if __name__ == "__main__":
    # HF Spaces requires port 7860
    port = int(os.getenv("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
