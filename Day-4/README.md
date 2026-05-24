# 📅 Day 4 — Batch Reviews & Side-by-Side Comparison

> "One review at a time is a toy. A hundred at a time is a tool."

Today we level up the app from a single-review demo into something a small business could actually use.

---

## 🎯 What You'll Learn Today

- How to handle **multiple inputs** in a single function call
- How to use a better Hugging Face model that supports **Neutral** + confidence per class
- How to display results as a **table** in Gradio (`gr.Dataframe`)
- How to compare **two AI engines side by side**

---

## 🤔 The Problem

Yesterday's app analyses **one** review. A real shop has **hundreds**. We need:
1. A way to paste many reviews at once (one per line is the simplest UX).
2. Two engines analysing each review (Hugging Face for speed + confidence, OpenAI for reasoning).
3. A side-by-side table so a human can decide who they trust more.

This is **also a great evaluation pattern**: comparing models head-to-head is how AI engineers pick the right tool for a job.

---

## 💡 The Solution

Two small Python files:

- `hf_analyzer.py` — uses `cardiffnlp/twitter-roberta-base-sentiment-latest`, a popular HF model that returns a probability for *each* of Positive / Negative / Neutral.
- `openai_analyzer.py` — same as Day 2.

Then an updated `app.py` that:
1. Splits the input by newlines into a list of reviews.
2. For each review, calls **both** analyzers.
3. Builds a list of rows: `[review, HF sentiment, HF confidence, OpenAI sentiment, OpenAI reason]`.
4. Shows it in a Gradio dataframe.

---

## 🛠️ Step 1 — Install

From `Day-4/`:

```bash
pip install -r requirements.txt
```

The first run will download the new HF model (~500MB). Make a coffee.

---

## 🧑‍💻 Step 2 — The Code

### `hf_analyzer.py` — the Hugging Face engine

```python
# hf_analyzer.py — Day 4
# A better HF model: it returns a probability for Positive, Negative AND Neutral.

from transformers import pipeline

# return_all_scores=True → we get the probability for every label, not just the top one.
_hf = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    top_k=None,   # equivalent to "give me every label's score"
)

# The model uses cryptic labels ('LABEL_0'…); this maps them to human words.
# (For this specific model the labels are already 'negative'/'neutral'/'positive',
#  but we normalise the capitalisation here to match OpenAI's output.)
_LABEL_FIX = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}

def analyze(review: str) -> dict:
    """Return the winning sentiment + its confidence."""
    all_scores = _hf(review)[0]                              # list of {label, score}
    best = max(all_scores, key=lambda x: x["score"])         # pick highest score
    return {
        "sentiment":  _LABEL_FIX.get(best["label"].lower(), best["label"]),
        "confidence": round(best["score"], 4),               # 0.0 → 1.0
    }
```

### `openai_analyzer.py` — unchanged from Day 2

(copy it over, no changes needed)

### `app.py` — the new Gradio UI

```python
# app.py — Day 4
# Batch input + side-by-side HF vs OpenAI comparison.

import gradio as gr
import pandas as pd
from hf_analyzer import analyze as hf_analyze
from openai_analyzer import analyze as oai_analyze

def analyze_batch(text_block: str) -> pd.DataFrame:
    """Take many reviews (one per line) and return a comparison table."""
    reviews = [line.strip() for line in text_block.splitlines() if line.strip()]
    rows = []
    for r in reviews:
        hf  = hf_analyze(r)
        oai = oai_analyze(r)
        rows.append({
            "Review":         r[:120] + ("…" if len(r) > 120 else ""),
            "HF Sentiment":   hf["sentiment"],
            "HF Confidence":  f"{hf['confidence']:.0%}",   # nice percentage string
            "OpenAI Sentiment": oai["sentiment"],
            "OpenAI Reason":  oai["reason"],
        })
    return pd.DataFrame(rows)

demo = gr.Interface(
    fn=analyze_batch,
    inputs=gr.Textbox(
        lines=10,
        placeholder="Paste one review per line…",
        label="Reviews (one per line)",
    ),
    outputs=gr.Dataframe(label="Side-by-side comparison", wrap=True),
    title="🛒 Product Review Sentiment Analyzer — Batch Mode",
    description="Compare Hugging Face (fast, with confidence) against "
                "OpenAI (slower, with reasoning) for many reviews at once.",
    examples=[[
        "I absolutely love this product, best purchase of the year!\n"
        "Worst experience ever. The item broke in two days.\n"
        "It works, I guess.\n"
        "Oh great, ANOTHER broken charger. Exactly what I wanted.\n"
        "Delivery was super quick but the packaging was damaged."
    ]],
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
```

### 🧠 What's new and why

| Idea | Why it matters |
|------|----------------|
| `text.splitlines()` + strip | Simplest "batch input" UX possible — no CSV upload required yet. |
| `pandas.DataFrame` | Gradio's `gr.Dataframe` understands pandas natively. Free table rendering. |
| Two engines per row | Lets the user **trust but verify** — a core LLMOps idea. |
| `top_k=None` in the HF pipeline | Returns probability of *every* class so we can pick the winner ourselves and also display its confidence. |

---

## ▶️ Try It Yourself

```bash
python app.py
```

Paste the example reviews (or use the example button), hit Submit, and you'll see a clean table with **5 columns**.

Notice things like:
- HF sometimes calls something "Neutral" while OpenAI calls it "Negative" — that's the value of a second opinion.
- HF is much **faster** (it's a small local model). OpenAI is **smarter** (real reasoning).
- The sarcastic charger review is now correctly **Negative** in both columns 🎉.

---

## 🧪 Mini-Experiments

- Add a 6th column showing the **agreement**: ✅ if both engines agree, ⚠️ if not. (Hint: just compare the two sentiment strings.)
- Add a `gr.File` input that accepts a `.txt` file of reviews and reads it with `open()`.
- Sort the resulting DataFrame so all Negative reviews appear first.

---

## 🔭 Tomorrow's Preview — Day 5

We have *labels*. Tomorrow we want *insights*. The boss doesn't only want to know "35% negative" — she wants to know **WHY** they're negative. Is it the delivery? The pricing? The build quality?

On Day 5 we'll add:
- **Aspect-based analysis** (e.g. *Delivery: Negative, Quality: Positive*)
- **Top keyword extraction** across all reviews
- An **overall product score** (X out of 10)
- Auto-translation for non-English reviews

See you on **[Day 5 →](../Day-5)**.
