# 📅 Day 3 — Building the Gradio Interface

> "Code that nobody can use isn't a product. It's a hobby."

You now have a working sentiment function (Day 2). Today we turn it into a **real web app** that anyone — your friend, your boss, your grandma — can open in a browser.

We won't write a single line of HTML, CSS, or JavaScript. We'll use **Gradio**, a library specifically designed to wrap Python functions in a UI.

---

## 🎯 What You'll Learn Today

- What Gradio is and why AI engineers love it
- How to wrap any Python function in a web interface using `gr.Interface`
- Adding labels, examples, and a title to make the UI feel polished
- How to share your app instantly with a public link

---

## 🤔 The Problem

Right now, the only way to use our analyzer is:
1. Install Python
2. Install our packages
3. Run a script in a terminal
4. Read JSON output

That's fine for *us*, but useless for non-developers. The product won't have impact until people who *aren't* engineers can use it.

---

## 💡 The Solution

Gradio turns a Python function like this:

```python
def analyze(review): ...
```

into a fully working browser app, with one line:

```python
gr.Interface(fn=analyze, inputs="text", outputs="json").launch()
```

That's it. We get a textbox, a Submit button, an output area, and a local web server — all for free.

---

## 🛠️ Step 1 — Install Gradio

Inside your `Day-3/` folder, with your venv active:

```bash
pip install -r requirements.txt
```

(`requirements.txt` here includes everything from Day 2 plus `gradio`.)

Also copy your `.env` file from Day 2 into `Day-3/` (or set the `OPENAI_API_KEY` environment variable). Same key as yesterday.

---

## 🧑‍💻 Step 2 — The Code

Open `app.py`:

```python
# app.py — Day 3
# Same OpenAI analyzer as Day 2, now with a Gradio UI on top.

import json
import os
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

# ---------- The analyzer (copied from Day 2) ----------
load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = """You are a precise product-review sentiment analyst.
Reply with ONLY valid JSON: {"sentiment": "Positive"|"Negative"|"Neutral",
"reason": "one short sentence"}. No markdown, no extra keys."""

def analyze(review: str) -> dict:
    """Return {'sentiment': ..., 'reason': ...} for one review."""
    if not review.strip():
        return {"sentiment": "—", "reason": "Please paste a review first."}
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": review},
        ],
    )
    return json.loads(resp.choices[0].message.content)

# ---------- The UI ----------
demo = gr.Interface(
    fn=analyze,                                  # the function to call
    inputs=gr.Textbox(
        lines=4,
        placeholder="Paste a product review here…",
        label="Customer review",
    ),
    outputs=gr.JSON(label="Analysis"),
    title="🛒 Product Review Sentiment Analyzer",
    description="Paste a product review and let GPT-4o-mini tell you "
                "the sentiment and the reason behind it.",
    examples=[
        ["I absolutely love this product, best purchase of the year!"],
        ["Worst experience ever. The item broke in two days."],
        ["It works, I guess."],
        ["Oh great, ANOTHER broken charger. Exactly what I wanted."],
    ],
    allow_flagging="never",
)

if __name__ == "__main__":
    # share=True gives you a public link valid for 72 hours (great for demos).
    demo.launch()
```

### 🧠 The Gradio Mental Model

Gradio is built around **components**. Every input and output is a component:
- `gr.Textbox`, `gr.Slider`, `gr.Image`, `gr.Audio` → for inputs
- `gr.JSON`, `gr.Label`, `gr.Dataframe`, `gr.Image` → for outputs

`gr.Interface` says: *"Connect these inputs to this Python function, and show the result in these output components."* Gradio handles the rest — the form, the button, the layout, the HTTP server.

| Parameter | What it does |
|-----------|--------------|
| `fn=analyze` | The function to call when the user clicks Submit. |
| `inputs=...` | One or more components Gradio passes to `fn` as arguments. |
| `outputs=...` | One or more components Gradio fills with `fn`'s return value. |
| `examples=[...]` | Clickable example inputs at the bottom — huge for usability. |
| `allow_flagging="never"` | Hide the default "Flag" button we don't need. |

---

## ▶️ Try It Yourself

```bash
python app.py
```

Open the URL it prints (something like `http://127.0.0.1:7860`). You'll see:

- A textbox for the review
- A Submit button
- A JSON output area
- Clickable example reviews at the bottom

Paste a review, hit Submit, and watch your AI go to work in the browser.

### Want a public link?
Change the launch line to:

```python
demo.launch(share=True)
```

Gradio gives you a `https://xxxxxxxx.gradio.live` URL you can text to a friend. *(It expires after 72 hours; for permanent hosting see Day 6.)*

---

## 🧪 Mini-Experiments

- Add a slider for `temperature` and pass it into `analyze()`. Watch how higher values give wilder reasons.
- Swap `outputs=gr.JSON()` for `outputs=[gr.Label(label="Sentiment"), gr.Textbox(label="Reason")]` and split the return value into two outputs. (Hint: return a tuple `(sentiment, reason)`.)
- Change the `title` and `description` to something fun.

---

## 🔭 Tomorrow's Preview — Day 4

Right now the app analyses **one review at a time**. Businesses want to drop in **a whole list** and get back a table.

Tomorrow we will:
- Accept many reviews at once (one per line)
- Run **both** Hugging Face *and* OpenAI on each one
- Show a comparison **table** with confidence bars
- Use a better HF model that supports Neutral

See you on **[Day 4 →](../Day-4)**.
