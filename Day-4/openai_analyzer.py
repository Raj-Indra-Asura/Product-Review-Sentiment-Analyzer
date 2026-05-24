# openai_analyzer.py — Day 4 (unchanged from Day 2)
# Sentiment + reasoning powered by OpenAI.

import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = """You are a precise product-review sentiment analyst.
Reply with ONLY valid JSON: {"sentiment": "Positive"|"Negative"|"Neutral",
"reason": "one short sentence"}. No markdown, no extra keys."""


def analyze(review: str) -> dict:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": review},
        ],
    )
    return json.loads(resp.choices[0].message.content)
