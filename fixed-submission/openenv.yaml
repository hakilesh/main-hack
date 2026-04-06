name: crowd-ops
version: "1.0.0"
description: >
  A crowd-sourced data labeling environment where an AI agent annotates text
  snippets for sentiment, topic, and spam classification. Simulates real-world
  human-in-the-loop data pipeline tasks used in ML training workflows.
author: openenv-community
tags: [nlp, labeling, annotation, crowd-ops, real-world, data-pipeline]
license: MIT

tasks:
  - id: sentiment-labeling
    name: Sentiment Labeling
    difficulty: easy
    description: >
      Label 6 text snippets as positive, negative, or neutral sentiment.
      Incremental reward per correct label. Score = accuracy + coverage bonus.
    max_steps: 20
    reward_range: [0.0, 1.0]

  - id: topic-classification
    name: Topic Classification
    difficulty: medium
    description: >
      Classify 8 snippets into one of 6 topic categories: sports, technology,
      politics, health, entertainment, or other.
    max_steps: 25
    reward_range: [0.0, 1.0]

  - id: spam-detection
    name: Spam Detection
    difficulty: hard
    description: >
      Detect whether 10 messages are spam or not_spam. Hard cases include
      legitimate-looking phishing, formal-sounding spam, and casual legitimate
      messages designed to trip up over-eager classifiers.
    max_steps: 30
    reward_range: [0.0, 1.0]

observation_space:
  type: object
  fields:
    - name: items
      type: list[TextItem]
      description: All items in the current batch with id, text, preview, task_type
    - name: active_item
      type: TextItem | null
      description: Full item content after a read() action
    - name: labeled_ids
      type: list[str]
      description: IDs of items already labeled this episode
    - name: skipped_ids
      type: list[str]
      description: IDs of items the agent chose to skip
    - name: step_number
      type: int
    - name: task_id
      type: str
    - name: instructions
      type: str
    - name: feedback
      type: str | null
      description: Human-readable result of the last action

action_space:
  type: object
  fields:
    - name: action_type
      type: enum[read, label, skip, done]
    - name: item_id
      type: str | null
    - name: label
      type: LabelPayload | null
      description: >
        Contains item_id + one of: sentiment, topic, spam — plus confidence (0-1)

docker:
  port: 7860
  health_check: /health

api:
  base_path: /
  endpoints:
    - POST /reset
    - POST /api/v1/reset
    - POST /api/v1/step
    - GET  /api/v1/state
    - GET  /health
