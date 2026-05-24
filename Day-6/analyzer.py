# analyzer.py — Day 6
# Wraps OpenAI with versioned prompts + automatic logging.

import json
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from logger import log_result

# ----- 1) Load the versioned prompt from a text file -----
PROMPT_FILE    = Path(__file__).parent / "prompts" / "sentiment_prompt.txt"
PROMPT_TEXT    = PROMPT_FILE.read_text(encoding="utf-8")
PROMPT_VERSION = PROMPT_FILE.stem        # e.g. 'sentiment_prompt'

# ----- 2) OpenAI client -----
load_dotenv()
client = OpenAI()
MODEL = "gpt-4o-mini"


def deep_analyze(review: str) -> dict:
    """Analyse one review and log the result."""
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": PROMPT_TEXT},
            {"role": "user",   "content": review},
        ],
    )
    result = json.loads(resp.choices[0].message.content)

    # 🪵 Audit trail — fire and forget.
    log_result(
        prompt_version=PROMPT_VERSION,
        model=MODEL,
        review=review,
        result=result,
    )
    return result


# ----- 3) Aggregation helpers (same as Day 5) -----
_SENT_TO_VALUE = {"Positive": 1.0, "Neutral": 0.5, "Negative": 0.0}


def overall_score(results):
    if not results:
        return 0.0
    vals = [_SENT_TO_VALUE.get(r["sentiment"], 0.5) for r in results]
    return round((sum(vals) / len(vals)) * 10, 1)


def top_keywords(results, polarity, n=10):
    bag = []
    for r in results:
        bag.extend(r.get("keywords", {}).get(polarity, []))
    bag = [w.strip().lower() for w in bag if w and w.strip()]
    return Counter(bag).most_common(n)


def aspect_summary(results):
    out = {}
    for r in results:
        for a in r.get("aspects", []):
            out.setdefault(a["aspect"], {"Positive": 0, "Negative": 0, "Neutral": 0})
            out[a["aspect"]][a["sentiment"]] += 1
    return out
