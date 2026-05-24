# Day 2: Sentiment + reasoning, powered by OpenAI.
# Builds on Day 1 by adding a third label (Neutral) and a written reason.

import os
import json
from dotenv import load_dotenv     # loads variables from .env into os.environ
from openai import OpenAI

# 1️⃣ Load the API key from .env so it never appears in the code.
load_dotenv()
client = OpenAI()  # automatically reads OPENAI_API_KEY from the environment

# 2️⃣ The SYSTEM prompt sets the AI's "role" and rules.
#    This is the heart of prompt engineering: a clear job description.
SYSTEM_PROMPT = """You are a precise product-review sentiment analyst.
For the review the user gives you, reply with ONLY valid JSON in this exact shape:
{"sentiment": "Positive" | "Negative" | "Neutral", "reason": "one short sentence"}
No markdown, no extra keys, no text outside the JSON."""


def analyze(review: str) -> dict:
    """Send one review to OpenAI and return a Python dict."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",     # cheap + fast + plenty smart for this task
        temperature=0,           # 0 = deterministic, good for classification
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": review},
        ],
    )
    raw = response.choices[0].message.content   # the model's reply (a JSON string)
    return json.loads(raw)                      # turn the JSON string into a dict


# 3️⃣ Quick demo when this file is run directly.
if __name__ == "__main__":
    reviews = [
        "I absolutely love this product, best purchase of the year!",
        "Worst experience ever. The item broke in two days.",
        "It works, I guess.",
        "Oh great, ANOTHER broken charger. Exactly what I wanted.",  # sarcasm 🔥
    ]
    for r in reviews:
        result = analyze(r)
        print(f"📝 {r}")
        print(f"   → {result['sentiment']}: {result['reason']}\n")
