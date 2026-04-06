"""
env/dataset.py — Text items with ground-truth labels for all 3 tasks.
"""
from typing import Any, Dict, List

# ─── Task 1: Sentiment Labeling (Easy) ────────────────────────────────────────
SENTIMENT_ITEMS: List[Dict[str, Any]] = [
    {
        "id": "s001",
        "text": "I absolutely loved the product! It exceeded all my expectations and the delivery was super fast.",
        "task_type": "sentiment",
        "ground_truth": "positive",
    },
    {
        "id": "s002",
        "text": "Terrible experience. The item broke after one use and customer support ignored my emails.",
        "task_type": "sentiment",
        "ground_truth": "negative",
    },
    {
        "id": "s003",
        "text": "The package arrived on Tuesday. It contains the items I ordered.",
        "task_type": "sentiment",
        "ground_truth": "neutral",
    },
    {
        "id": "s004",
        "text": "Worst purchase I have ever made. Complete waste of money. Never buying again.",
        "task_type": "sentiment",
        "ground_truth": "negative",
    },
    {
        "id": "s005",
        "text": "Great quality and very comfortable. Highly recommend to anyone looking for value.",
        "task_type": "sentiment",
        "ground_truth": "positive",
    },
    {
        "id": "s006",
        "text": "The store opens at 9 AM and closes at 6 PM on weekdays.",
        "task_type": "sentiment",
        "ground_truth": "neutral",
    },
]

# ─── Task 2: Topic Classification (Medium) ────────────────────────────────────
TOPIC_ITEMS: List[Dict[str, Any]] = [
    {
        "id": "t001",
        "text": "The home team won the championship after a thrilling overtime match last night.",
        "task_type": "topic",
        "ground_truth": "sports",
    },
    {
        "id": "t002",
        "text": "The new AI chip promises 10x faster inference speeds compared to its predecessor.",
        "task_type": "topic",
        "ground_truth": "technology",
    },
    {
        "id": "t003",
        "text": "The senate voted to pass the new infrastructure bill with bipartisan support.",
        "task_type": "topic",
        "ground_truth": "politics",
    },
    {
        "id": "t004",
        "text": "Doctors recommend at least 30 minutes of moderate exercise five days a week.",
        "task_type": "topic",
        "ground_truth": "health",
    },
    {
        "id": "t005",
        "text": "The sequel to the blockbuster film broke opening weekend box office records worldwide.",
        "task_type": "topic",
        "ground_truth": "entertainment",
    },
    {
        "id": "t006",
        "text": "Local farmers markets typically operate on Saturday mornings in most cities.",
        "task_type": "topic",
        "ground_truth": "other",
    },
    {
        "id": "t007",
        "text": "The striker scored a hat-trick in the final 20 minutes of the derby match.",
        "task_type": "topic",
        "ground_truth": "sports",
    },
    {
        "id": "t008",
        "text": "A new study links excessive screen time to increased anxiety in teenagers.",
        "task_type": "topic",
        "ground_truth": "health",
    },
]

# ─── Task 3: Spam Detection (Hard) ────────────────────────────────────────────
SPAM_ITEMS: List[Dict[str, Any]] = [
    {
        "id": "sp001",
        "text": "CONGRATULATIONS! You have been selected as our lucky winner. Click here to claim your $1000 prize NOW!!!",
        "task_type": "spam",
        "ground_truth": "spam",
    },
    {
        "id": "sp002",
        "text": "Hi John, just following up on our meeting yesterday. Can we schedule a call for Thursday?",
        "task_type": "spam",
        "ground_truth": "not_spam",
    },
    {
        "id": "sp003",
        "text": "Make $5000 from home every week! No experience needed. Limited spots available. Act fast!",
        "task_type": "spam",
        "ground_truth": "spam",
    },
    {
        "id": "sp004",
        "text": "Your Amazon order #112-9823456 has been shipped and will arrive by Friday.",
        "task_type": "spam",
        "ground_truth": "not_spam",
    },
    {
        "id": "sp005",
        "text": "Dear valued customer, your account has been suspended. Verify your details immediately: http://fake-bank.xyz",
        "task_type": "spam",
        "ground_truth": "spam",
    },
    {
        "id": "sp006",
        "text": "Hey! Are you free this weekend? We're planning a small get-together at my place.",
        "task_type": "spam",
        "ground_truth": "not_spam",
    },
    {
        "id": "sp007",
        "text": "Buy cheap Rx meds online! No prescription needed. Lowest prices guaranteed!!!",
        "task_type": "spam",
        "ground_truth": "spam",
    },
    {
        "id": "sp008",
        "text": "Please find attached the Q3 financial report as discussed in today's board meeting.",
        "task_type": "spam",
        "ground_truth": "not_spam",
    },
    {
        "id": "sp009",
        "text": "You owe back taxes. Call us immediately or face legal action. Pay now via gift cards.",
        "task_type": "spam",
        "ground_truth": "spam",
    },
    {
        "id": "sp010",
        "text": "Reminder: your dentist appointment is scheduled for Monday at 2:30 PM.",
        "task_type": "spam",
        "ground_truth": "not_spam",
    },
]


def get_task_items(task_id: str) -> List[Dict[str, Any]]:
    """Return the dataset for a given task_id."""
    return {
        "sentiment-labeling": SENTIMENT_ITEMS,
        "topic-classification": TOPIC_ITEMS,
        "spam-detection": SPAM_ITEMS,
    }.get(task_id, [])