# 📅 Day 5 — Aspects, Keywords, Overall Score & Language Detection

> "Sentiment tells you the temperature. Aspects tell you where the fire is."

We can already classify many reviews at once. Today we turn the analyzer into something a *manager* would actually love — answers to:

- **What** are customers complaining about? (delivery? price? quality?)
- **Which words** keep coming up in the praise vs the complaints?
- **How well** is this product doing overall, out of 10?
- And does it still work for reviews **in other languages**?

---

## 🎯 What You'll Learn Today

- **Aspect-Based Sentiment Analysis (ABSA)** — extracting which feature a sentiment refers to
- Designing a more advanced JSON output from a prompt
- Aggregating results across many reviews to produce keyword lists and a final score
- Using OpenAI to auto-detect and translate non-English reviews

---

## 🤔 The Problem

A boss reads our Day 4 table and says:

> *"Great, 35% of my customers are negative. But WHY? Should I fire my delivery partner, lower my price, or improve my product?"*

A single sentiment label can't answer that. We need to break each review into its **aspects** — the *things* being judged — and apply sentiment to each one.

Example:
> *"The phone is gorgeous and the camera is amazing, but the battery dies in 4 hours and delivery took 3 weeks."*

This should yield:
- Design: Positive
- Camera: Positive
- Battery: Negative
- Delivery: Negative

That's **gold** to a business.

---

## 💡 The Solution

We extend our OpenAI prompt to return **a richer JSON object** containing:

```json
{
  "sentiment": "Negative",
  "reason": "...",
  "language": "en",
  "translation": "..." | null,
  "aspects": [
    {"aspect": "Battery",  "sentiment": "Negative"},
    {"aspect": "Delivery", "sentiment": "Negative"},
    {"aspect": "Camera",   "sentiment": "Positive"}
  ],
  "keywords": {"positive": ["gorgeous","amazing"], "negative": ["dies","took 3 weeks"]}
}
```

Then in Python we:
1. Loop the function over every review.
2. Pool the aspects into a **summary table** (aspect → count of Pos/Neg/Neu).
3. Pool the keywords across all reviews into **top-10 positive** and **top-10 negative** lists.
4. Convert the sentiment counts into a single **score out of 10**.

All of this stays in **one extra Python file** (`aspects.py`) and a small upgrade to `app.py`.

---

## 🛠️ Step 1 — Install

From `Day-5/`:

```bash
pip install -r requirements.txt
```

(Same as Day 4 — nothing new to install.)

---

## 🧑‍💻 Step 2 — The Code

### `aspects.py` — the upgraded OpenAI engine

```python
# aspects.py — Day 5
# Asks OpenAI for sentiment + aspects + keywords + language in one call.

import json
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = """You are a product-review analyst.
For the review, return ONLY valid JSON with this exact shape:

{
  "sentiment": "Positive" | "Negative" | "Neutral",
  "reason":    "one short sentence",
  "language":  "ISO 639-1 code, e.g. en, es, hi",
  "translation": "English translation if language != en, else null",
  "aspects":   [{"aspect": "Battery", "sentiment": "Negative"}, ...],
  "keywords":  {"positive": ["..."], "negative": ["..."]}
}

Rules:
- Aspects are concrete product features ('Battery', 'Delivery', 'Price', 'Camera').
- Keywords are 1-2 word phrases taken directly from the review.
- No markdown, no extra keys, no text outside the JSON."""


def deep_analyze(review: str) -> dict:
    """Run the full Day-5 analysis on one review."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": review},
        ],
    )
    return json.loads(resp.choices[0].message.content)


# ---------- Aggregation helpers ----------

# Map sentiments to numeric values, used to compute the 0-10 product score.
_SENT_TO_VALUE = {"Positive": 1.0, "Neutral": 0.5, "Negative": 0.0}


def overall_score(results: list[dict]) -> float:
    """Average sentiment value across all reviews → 0–10 scale."""
    if not results:
        return 0.0
    values = [_SENT_TO_VALUE.get(r["sentiment"], 0.5) for r in results]
    return round((sum(values) / len(values)) * 10, 1)


def top_keywords(results: list[dict], polarity: str, n: int = 10) -> list[tuple]:
    """Most frequent positive OR negative keywords across all reviews."""
    bag = []
    for r in results:
        bag.extend(r.get("keywords", {}).get(polarity, []))
    # Lower-case so "Battery" and "battery" merge; strip punctuation/spaces.
    bag = [w.strip().lower() for w in bag if w and w.strip()]
    return Counter(bag).most_common(n)


def aspect_summary(results: list[dict]) -> dict:
    """Per-aspect counts of Positive / Negative / Neutral."""
    summary: dict = {}
    for r in results:
        for a in r.get("aspects", []):
            name = a["aspect"]
            sent = a["sentiment"]
            summary.setdefault(name, {"Positive": 0, "Negative": 0, "Neutral": 0})
            summary[name][sent] = summary[name].get(sent, 0) + 1
    return summary
```

### 🧠 What's going on?

| Function | One-line purpose |
|----------|------------------|
| `deep_analyze` | Asks GPT-4o-mini for the *whole picture* of one review (sentiment, reason, aspects, keywords, language). |
| `overall_score` | Maps each sentiment to a number (Pos=1, Neu=0.5, Neg=0) and averages → a friendly 0–10 score. |
| `top_keywords` | Uses `collections.Counter` (the secret weapon of Python) to find the most-repeated words. |
| `aspect_summary` | Tallies how often each aspect (Delivery, Price…) is praised or criticised. |

### `app.py` — the new dashboard UI

```python
# app.py — Day 5
# Full dashboard: deep analysis + summary + keywords + product score.

import gradio as gr
import pandas as pd

from aspects import (
    deep_analyze,
    overall_score,
    top_keywords,
    aspect_summary,
)

def run(text_block: str):
    reviews = [l.strip() for l in text_block.splitlines() if l.strip()]
    if not reviews:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "—"

    # 1) Analyse each review
    results = [deep_analyze(r) for r in reviews]

    # 2) Per-review table
    per_review = pd.DataFrame([{
        "Review":      r[:80] + ("…" if len(r) > 80 else ""),
        "Language":    res["language"],
        "Sentiment":   res["sentiment"],
        "Reason":      res["reason"],
        "Translation": res.get("translation") or "",
    } for r, res in zip(reviews, results)])

    # 3) Aspect summary table
    aspects = aspect_summary(results)
    aspect_df = pd.DataFrame([
        {"Aspect": a, **counts} for a, counts in aspects.items()
    ])

    # 4) Top keywords (positive / negative)
    pos_df = pd.DataFrame(top_keywords(results, "positive"),
                          columns=["Positive keyword", "Mentions"])
    neg_df = pd.DataFrame(top_keywords(results, "negative"),
                          columns=["Negative keyword", "Mentions"])

    # 5) Overall product score
    score = f"⭐ Overall product score: **{overall_score(results)} / 10**"

    return per_review, aspect_df, pos_df, neg_df, score


with gr.Blocks(title="🛒 Product Review Analyzer — Day 5") as demo:
    gr.Markdown("## 🛒 Product Review Sentiment Analyzer\n"
                "Paste one review per line. We will return a per-review breakdown, "
                "an aspect summary, top keywords and an overall product score.")

    inp = gr.Textbox(lines=10, label="Reviews (one per line)")
    btn = gr.Button("Analyse", variant="primary")

    score_box = gr.Markdown()
    per_review_tbl = gr.Dataframe(label="Per-review breakdown", wrap=True)
    aspect_tbl     = gr.Dataframe(label="Aspect summary")
    with gr.Row():
        pos_tbl = gr.Dataframe(label="Top positive keywords")
        neg_tbl = gr.Dataframe(label="Top negative keywords")

    btn.click(
        fn=run,
        inputs=inp,
        outputs=[per_review_tbl, aspect_tbl, pos_tbl, neg_tbl, score_box],
    )

if __name__ == "__main__":
    demo.launch()
```

### 🧠 New Gradio concept: `gr.Blocks`

`gr.Interface` is great for one-function apps. But once you have multiple outputs in custom layouts, `gr.Blocks` is the way. Think of `Blocks` as a layout container:

- `gr.Markdown` → rich text
- `gr.Row()` / `gr.Column()` → arrange components horizontally / vertically
- `btn.click(fn, inputs, outputs)` → wire a button to a function

It's still pure Python — no HTML.

---

## ▶️ Try It Yourself

```bash
python app.py
```

Try this batch:

```
The phone is gorgeous and the camera is amazing, but the battery dies in 4 hours and delivery took 3 weeks.
Great value for money. Build quality is solid and shipping was fast.
Customer service was awful. They never replied to my emails.
El producto es excelente, lo recomiendo totalmente.
It works, I guess. Nothing special.
```

You'll get:
- A per-review breakdown (with **language detection** + **translation** of the Spanish review!)
- An aspect table showing *Delivery: 1 Neg, 1 Pos*, *Battery: 1 Neg*, *Camera: 1 Pos* etc.
- Top positive keywords (gorgeous, amazing, fast…)
- Top negative keywords (dies, awful, took 3 weeks…)
- A bold overall score, e.g. **⭐ 5.0 / 10**

That's a real analytics dashboard built in ~120 lines of Python.

---

## 🧪 Mini-Experiments

- Add an `aspects` filter dropdown that hides reviews not mentioning a chosen aspect.
- Show a bar chart of aspect sentiments using `gr.BarPlot` instead of a dataframe.
- Add a `gr.File` input that accepts a CSV and uses pandas to read it.

---

## 🔭 Tomorrow's Preview — Day 6 (Final Day!)

The app *works*, but it isn't yet "production-shaped". Tomorrow we add the **LLMOps polish** that separates a homework project from a portfolio project:

- 🗂️ **Prompt versioning** — move the prompt to a text file we can swap / A-B test
- 🧾 **Response logging** — write every analysis to `logs/results.csv` for auditing
- 🧹 Clean project layout & a final, polished `app.py`
- 🚀 **Deployment notes** — how to share your app on Hugging Face Spaces for free

See you on **[Day 6 →](../Day-6)**. You're almost there!
