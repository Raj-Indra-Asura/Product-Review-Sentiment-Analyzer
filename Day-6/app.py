# app.py — Day 6 (final)
# Full Gradio dashboard backed by versioned prompts + CSV logging.

import gradio as gr
import pandas as pd

from analyzer import (
    deep_analyze,
    overall_score,
    top_keywords,
    aspect_summary,
    PROMPT_VERSION,
    MODEL,
)


def run(text_block: str):
    reviews = [l.strip() for l in text_block.splitlines() if l.strip()]
    if not reviews:
        empty = pd.DataFrame()
        return empty, empty, empty, empty, "—"

    results = [deep_analyze(r) for r in reviews]

    per_review = pd.DataFrame([{
        "Review":      r[:80] + ("…" if len(r) > 80 else ""),
        "Language":    res.get("language", ""),
        "Sentiment":   res.get("sentiment", ""),
        "Reason":      res.get("reason", ""),
        "Translation": res.get("translation") or "",
    } for r, res in zip(reviews, results)])

    aspect_df = pd.DataFrame([{"Aspect": a, **counts}
                              for a, counts in aspect_summary(results).items()])

    pos_df = pd.DataFrame(top_keywords(results, "positive"),
                          columns=["Positive keyword", "Mentions"])
    neg_df = pd.DataFrame(top_keywords(results, "negative"),
                          columns=["Negative keyword", "Mentions"])

    score = f"⭐ Overall product score: **{overall_score(results)} / 10**"
    return per_review, aspect_df, pos_df, neg_df, score


with gr.Blocks(title="🛒 Product Review Sentiment Analyzer") as demo:
    gr.Markdown(
        "## 🛒 Product Review Sentiment Analyzer\n"
        "Paste one review per line. The app returns per-review sentiment, "
        "aspect summaries, top keywords and an overall product score.\n\n"
        f"*Powered by `{MODEL}` · prompt version `{PROMPT_VERSION}` · "
        "every analysis is logged to `logs/results.csv`.*"
    )

    inp = gr.Textbox(lines=10, label="Reviews (one per line)")
    btn = gr.Button("Analyse", variant="primary")

    score_box      = gr.Markdown()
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
