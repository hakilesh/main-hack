---
title: Crowd-Ops Data Labeling OpenEnv
emoji: 🏷️
colorFrom: green
colorTo: teal
sdk: docker
pinned: false
tags:
  - openenv
  - reinforcement-learning
  - nlp
  - data-labeling
  - annotation
  - real-world
license: mit
---

# 🏷️ Crowd-Ops Data Labeling OpenEnv

An OpenEnv-compliant environment where an AI agent performs **crowd-sourced text annotation** — the same task that powers real ML training pipelines.

---

## Tasks

| Task | Difficulty | Items | Label Space |
|------|-----------|-------|-------------|
| `sentiment-labeling` | Easy | 6 | positive / negative / neutral |
| `topic-classification` | Medium | 8 | sports / technology / politics / health / entertainment / other |
| `spam-detection` | Hard | 10 | spam / not_spam |

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the environment server
python app.py

# 3. In a new terminal — run the baseline agent
export HF_TOKEN=your_token
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
python inference.py
```

---

## API

| Method | Endpoint | Body |
|--------|----------|------|
| GET | `/health` | — |
| POST | `/api/v1/reset` | `{"task_id": "sentiment-labeling"}` |
| POST | `/api/v1/step` | `CrowdOpsAction` JSON |
| GET | `/api/v1/state` | — |

### Example: full classify cycle

```bash
# Reset
curl -X POST http://localhost:8000/api/v1/reset \
     -H "Content-Type: application/json" \
     -d '{"task_id":"sentiment-labeling"}'

# Read item
curl -X POST http://localhost:8000/api/v1/step \
     -H "Content-Type: application/json" \
     -d '{"action_type":"read","item_id":"s001"}'

# Label item
curl -X POST http://localhost:8000/api/v1/step \
     -H "Content-Type: application/json" \
     -d '{"action_type":"label","label":{"item_id":"s001","sentiment":"positive","confidence":0.9}}'

# Finish
curl -X POST http://localhost:8000/api/v1/step \
     -H "Content-Type: application/json" \
     -d '{"action_type":"done"}'
```

---

## Reward Design

- **Correct label** → `+confidence` (up to +1.0 per item)
- **Wrong label** → `-0.1 × confidence`
- **Skip** → `-0.02` (small penalty)
- **Invalid action** → `-0.01`
- **Coverage bonus** → `+0.1` if ≥80% of items labeled

Rewards are **dense** — the agent gets a signal on every label, not just at episode end.

---

## Docker

```bash
docker build -t crowd-ops-env .
docker run -p 8000:8000 crowd-ops-env
```

---

## Project Structure

```
openenv-crowd-ops/
├── app.py              ← FastAPI server
├── models.py           ← Pydantic typed models
├── inference.py        ← Baseline inference script
├── openenv.yaml        ← OpenEnv spec metadata
├── requirements.txt
├── Dockerfile
├── README.md
└── env/
    ├── __init__.py
    ├── environment.py  ← reset() / step() / state()
    ├── dataset.py      ← Text items + ground truth
    └── graders.py      ← Deterministic scorers
```