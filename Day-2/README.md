# 📅 Day 2 — Adding OpenAI for Deep Reasoning

> "Yesterday the model told us *what*. Today we'll teach it to tell us *why*."

Yesterday you ran a Hugging Face model that returned **POSITIVE / NEGATIVE** + a score. That's great for speed, but it can't *explain itself*, and it doesn't know **Neutral**.

Today we add the **OpenAI API** so we can get a smarter, more nuanced verdict — with a reason in plain English.

---

## 🎯 What You'll Learn Today

- How to call the OpenAI Chat Completions API from Python
- The difference between a **system prompt** and a **user prompt** (prompt engineering basics)
- How to make an LLM return structured **JSON** so our code can use it
- How to safely store your API key using a `.env` file

---

## 🤔 The Problem

Look at this review: *"It works, I guess."*

Yesterday's model says: **POSITIVE (76%)** ❌

But that's not really positive — it's neutral and slightly disappointed. A small Hugging Face model can't catch that nuance. Also, it can't tell us *why* it made its decision, which is bad for trust.

We need something smarter — something that can read between the lines.

---

## 💡 The Solution

OpenAI's GPT models are huge LLMs trained on the entire internet. They are excellent at:
- Understanding nuance and sarcasm
- Outputting structured data (JSON) when asked
- Explaining their reasoning

We will write a **prompt** that says: *"You are a sentiment analyst. For the review I give you, return JSON with `sentiment` (Positive/Negative/Neutral) and a one-sentence `reason`."*

That's it. Prompt engineering = writing very clear instructions in English.

---

## 🛠️ Step 1 — Carry Forward Yesterday's Setup

If you already created a virtual environment yesterday, **activate it** and we'll just add two new packages:

```bash
# From Day-2/
pip install -r requirements.txt
```

This installs `openai` (the official client) and `python-dotenv` (to load secrets from a file).

---

## 🛠️ Step 2 — Add Your OpenAI API Key (the safe way)

1. Get a key from <https://platform.openai.com/api-keys>
2. Create a file called `.env` inside `Day-2/`
3. Add this single line (no spaces, no quotes):

```
OPENAI_API_KEY=sk-your-real-key-goes-here
```

4. **Never commit `.env` to git.** A `.gitignore` is already provided.

> 🔐 Why this matters: hard-coding a key into your script and pushing it to GitHub is the #1 way developers leak credentials. `.env` keeps it on your machine only.

---

## 🧑‍💻 Step 3 — The Code

Open `openai_analyzer.py`:

```python
# openai_analyzer.py
# Day 2: Sentiment + reasoning, powered by OpenAI.

import os
import json
from dotenv import load_dotenv     # loads variables from .env into os.environ
from openai import OpenAI

# 1️⃣ Load the API key from .env so it never appears in the code.
load_dotenv()
client = OpenAI()  # automatically reads OPENAI_API_KEY from the environment

# 2️⃣ The SYSTEM prompt sets the AI's "role" and rules.
#    It's the most important piece of prompt engineering.
SYSTEM_PROMPT = """You are a precise product-review sentiment analyst.
For the review the user gives you, reply with ONLY valid JSON in this exact shape:
{"sentiment": "Positive" | "Negative" | "Neutral", "reason": "one short sentence"}
No markdown, no extra keys, no text outside the JSON."""

def analyze(review: str) -> dict:
    """Send one review to OpenAI and return a Python dict."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",          # cheap + fast + plenty smart for this task
        temperature=0,                # 0 = deterministic, good for classification
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": review},
        ],
    )
    raw = response.choices[0].message.content   # the model's reply (a JSON string)
    return json.loads(raw)                      # turn the JSON string into a dict

# 3️⃣ Run a quick demo when the file is executed directly.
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
```

### 🧠 What just happened?

| Concept | Plain-English explanation |
|---------|---------------------------|
| `system` message | The rules the AI must follow. Think "job description". |
| `user` message | The actual input we want analysed. Think "the customer's question". |
| `temperature=0` | How "creative" the model is. **0 = boring & consistent**, which is exactly what we want for classification. We'd use higher numbers for poetry or brainstorming. |
| `model="gpt-4o-mini"` | A small, fast, inexpensive OpenAI model — perfect for short tasks like ours. |
| Returning JSON | We *force* the model to reply in JSON so Python can use it directly. This is a fundamental prompt-engineering pattern. |

---

## ▶️ Try It Yourself

```bash
python openai_analyzer.py
```

Expected output (yours will vary slightly — that's normal):

```
📝 I absolutely love this product, best purchase of the year!
   → Positive: The reviewer expresses strong enthusiasm about their purchase.

📝 Worst experience ever. The item broke in two days.
   → Negative: The reviewer reports a defective product and a poor experience.

📝 It works, I guess.
   → Neutral: The reviewer is unenthusiastic and offers no strong opinion.

📝 Oh great, ANOTHER broken charger. Exactly what I wanted.
   → Negative: The sarcastic tone indicates frustration about a broken charger.
```

Notice two wins over Day 1:
- ✅ **Neutral** is now a real option
- ✅ **Sarcasm** is correctly detected

---

## 🧪 Mini-Experiments

- Change `temperature` to `1.0` and rerun. The reasons should become more varied and creative.
- Edit `SYSTEM_PROMPT` to demand a third field: `"keywords": ["..."]`. See how easy it is to extend behaviour with just English.
- Feed a non-English review like *"El producto es excelente, lo recomiendo."* — does GPT-4o-mini handle it? (Yes, it does.)

---

## 💸 A Word on Cost

`gpt-4o-mini` is extremely cheap — roughly **$0.15 per million input tokens**. Analysing one review costs *less than a thousandth of a cent*. You can experiment freely.

---

## 🔭 Tomorrow's Preview — Day 3

So far everything runs in the terminal. That's fine for us, but no real user wants to install Python just to read a sentiment label.

Tomorrow we wrap our `analyze()` function in a **Gradio web UI**: a real browser app you can share with a single link. It takes about 15 lines of code. You're going to love it.

See you on **[Day 3 →](../Day-3)**.
