# 📅 Day 6 — LLMOps Polish + Final App 🎉

> "Day 5 made it smart. Day 6 makes it shippable."

Welcome to the final day! Today is about turning your project from a notebook-y demo into something you would happily put in a portfolio or show in an interview.

We will:
1. Move the prompt out of the code into a **versioned text file** (so swapping prompts doesn't touch the code).
2. **Log every analysis to a CSV** for auditing and future evaluation.
3. Clean up the final `app.py` and folder structure.
4. Learn how to **deploy** the app for free on Hugging Face Spaces.

By the end you'll have a complete, polished, real-world AI engineering project. 🥳

---

## 🎯 What You'll Learn Today

- **Prompt versioning** — why and how (the simplest possible LLMOps technique)
- **Response logging** to CSV using the `csv` module
- Final project structure best practices
- How to deploy a Gradio app to **Hugging Face Spaces** in 5 minutes

---

## 🤔 The Problem

In a real company, prompts change *constantly*. A product manager says *"add the word 'concise'"*, a data scientist says *"return 4 aspects max"*, and so on. If your prompt lives inside a `.py` file, every tiny change requires:

- A code change
- A code review
- A redeploy

That's expensive friction. We want prompts to live in a **plain text file** that anyone (even non-developers) can edit.

Similarly, when something goes wrong — *"why did the model say Negative for this glowing review?"* — you need to look up the exact input/output. Without logging, that information is gone forever.

These two practices are the **absolute basics of LLMOps** (the discipline of operating LLM-based systems in production).

---

## 💡 The Solution

### 1️⃣ Prompt versioning (the simplest form)

We move the system prompt out of `aspects.py` and into `prompts/sentiment_prompt.txt`.
The file name itself is the "version" (`sentiment_prompt.txt`, later `sentiment_prompt_v2.txt`, etc.).
The Python code just does `open(...).read()`.

That's it. No fancy registry, no MLflow yet. Just a text file under version control. **This single change is what 80% of teams actually do.**

### 2️⃣ Response logging

After every `deep_analyze` call we append one row to `logs/results.csv`:

```
timestamp, prompt_version, model, review, sentiment, reason
```

This gives you a permanent audit trail — and a dataset you can later use to evaluate prompt changes (was v2 actually better than v1?).

---

## 🛠️ Step 1 — Install

From `Day-6/`:

```bash
pip install -r requirements.txt
```

(No new dependencies — `csv`, `datetime`, `pathlib` are all in the Python standard library.)

---

## 🗂️ Step 2 — Final Project Structure

```
Day-6/
├── app.py                    # Gradio UI (the finished app)
├── analyzer.py               # All the analysis logic (was aspects.py)
├── logger.py                 # Tiny CSV-logging helper
├── prompts/
│   └── sentiment_prompt.txt  # 🔑 Versioned system prompt
├── logs/
│   └── .gitkeep              # results.csv is auto-created on first run
└── requirements.txt
```

The actual files are already in this folder — read on for explanations.

---

## 🧑‍💻 Step 3 — The Code, Explained

### `prompts/sentiment_prompt.txt`

A plain text file holding the rules. **No Python here.** Anyone on the team can edit it — even your PM with a text editor.

### `analyzer.py`

```python
# analyzer.py — Day 6
# Wraps OpenAI with versioned prompts + automatic logging.

import json
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from logger import log_result

# ----- 1) Load the versioned prompt from a text file -----
PROMPT_FILE   = Path(__file__).parent / "prompts" / "sentiment_prompt.txt"
PROMPT_TEXT   = PROMPT_FILE.read_text(encoding="utf-8")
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
    if not results: return 0.0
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
```

### 🧠 What changed vs Day 5?

| Day 5 | Day 6 |
|-------|-------|
| Prompt hard-coded inside a Python string | Prompt loaded from `prompts/sentiment_prompt.txt` |
| No logging | Every call appends a row to `logs/results.csv` |
| `PROMPT_VERSION` doesn't exist | We capture the file stem as the version |

### `logger.py` — the tiny logger

```python
# logger.py — Day 6
# Append a row to logs/results.csv for every analysis.

import csv
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(__file__).parent / "logs" / "results.csv"
LOG_FILE.parent.mkdir(exist_ok=True)        # make sure the folder exists

# Header written only the first time the file is created.
_HEADER = ["timestamp", "prompt_version", "model",
           "review", "sentiment", "reason"]


def log_result(prompt_version: str, model: str,
               review: str, result: dict) -> None:
    """Append one analysis to results.csv (creates the file if needed)."""
    new_file = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(_HEADER)
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            prompt_version,
            model,
            review,
            result.get("sentiment", ""),
            result.get("reason", ""),
        ])
```

### 🧠 Why this is enough

A log line, a timestamp, a version, the input, the output. That's everything you need to later:

- Replay a problematic review
- Compare prompt v1 vs v2 (group rows by `prompt_version` and compare sentiment distributions)
- Build an evaluation dataset for free

**This is real LLMOps** — not a fancy SaaS platform, just rigour.

### `app.py` — the finished UI

It's the Day 5 UI, but it now imports from `analyzer.py` (which logs in the background). Nothing in the UI itself reveals that — that's the beauty of clean separation of concerns.

---

## ▶️ Try It Yourself

```bash
python app.py
```

Submit a batch of reviews. Then check:

```bash
cat logs/results.csv
```

You should see one row per review, with timestamp + prompt version + sentiment. **You are now a person who keeps audit logs of their AI system.** That's an upgrade.

---

## 🧪 Mini-Experiments

1. **Try prompt v2.** Copy the prompt file to `prompts/sentiment_prompt_v2.txt`, edit a rule (e.g. demand `aspects` max length 3), and point `PROMPT_FILE` at it. Re-run the app on the same reviews. Compare the CSV rows side by side. **You just performed an A/B test.** 🎉
2. **Filter the log:** open `results.csv` in Excel / pandas and group by `sentiment`. What's your true product score over time?

---

## 🚀 Deployment — Push It to the World

Your project deserves to be live. The easiest free option is **Hugging Face Spaces**:

1. Create a free account at <https://huggingface.co>.
2. Click **New Space** → choose **Gradio** as the SDK.
3. Upload all files from `Day-6/` (or `git push` to the Space's repo).
4. In the Space **Settings → Variables and secrets**, add `OPENAI_API_KEY` as a secret.
5. Wait ~2 minutes for the build. Done — your app has a public URL.

That's all. No Docker, no servers.

Alternative options:
- **Render.com / Railway.app** — free tier for Python apps
- **Streamlit Community Cloud** — if you rewrite the UI in Streamlit
- **AWS Lambda + API Gateway** — for the headless `analyzer.py` part

---

## 🎓 What You've Built

In 6 days you went from a stub README to a complete product:

✅ Pre-trained Hugging Face sentiment model (Day 1)
✅ OpenAI-powered reasoning + Neutral support (Day 2)
✅ Gradio web UI (Day 3)
✅ Batch input + side-by-side comparison (Day 4)
✅ Aspect-based analysis, keyword extraction, language detection, product score (Day 5)
✅ Prompt versioning, response logging, deployment-ready (Day 6)

That's a **portfolio-grade AI engineering project** that ticks every keyword in any modern job description: *Python, prompt engineering, LLM APIs, Hugging Face, Gradio, LLMOps*.

---

## 🙌 What's Next?

If you want to keep going on your own, here are great next steps:

- Add a `gr.File` CSV upload for thousands of reviews.
- Build a **dashboard view** (matplotlib / plotly) for trends over time using the log file.
- Add **caching** with `functools.lru_cache` so repeat reviews don't re-hit the API.
- Replace the CSV log with a **SQLite** database (only ~10 more lines).
- Set up a small **eval suite**: 50 hand-labeled reviews and a script that scores each prompt version.

But honestly — you've already done a lot. **Celebrate.** Then add this repo to your CV. 🎉

> *"You started with a sentence in a README. You ended with a real product. That's the whole job."*

— *End of journey. Thank you for following along.* 🛒✨
