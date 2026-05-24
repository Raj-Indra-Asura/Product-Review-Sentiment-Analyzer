# app.py — Day 3
# Same OpenAI analyzer as Day 2, now with a Gradio UI on top.

import json
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

# ---------- The analyzer (carried over from Day 2) ----------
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
    fn=analyze,                                  # the function Gradio calls on Submit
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
    # Use share=True to get a temporary public link.
    demo.launch()
