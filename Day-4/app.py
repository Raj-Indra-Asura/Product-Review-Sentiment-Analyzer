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
            "Review":           r[:120] + ("…" if len(r) > 120 else ""),
            "HF Sentiment":     hf["sentiment"],
            "HF Confidence":    f"{hf['confidence']:.0%}",
            "OpenAI Sentiment": oai["sentiment"],
            "OpenAI Reason":    oai["reason"],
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
    description=("Compare Hugging Face (fast, with confidence) against "
                 "OpenAI (slower, with reasoning) for many reviews at once."),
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
