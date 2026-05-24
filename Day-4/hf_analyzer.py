# hf_analyzer.py — Day 4
# A better HF model: returns a probability for Positive, Negative AND Neutral.

from transformers import pipeline

# top_k=None → return the score for every label, not only the winner.
_hf = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    top_k=None,
)

# Normalise label casing so it lines up with what OpenAI returns.
_LABEL_FIX = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}


def analyze(review: str) -> dict:
    """Return the winning sentiment + its confidence (0.0 → 1.0)."""
    all_scores = _hf(review)[0]                       # [{label, score}, ...]
    best = max(all_scores, key=lambda x: x["score"])  # pick highest score
    return {
        "sentiment":  _LABEL_FIX.get(best["label"].lower(), best["label"]),
        "confidence": round(best["score"], 4),
    }


if __name__ == "__main__":
    for r in [
        "I absolutely love this product!",
        "It works, I guess.",
        "Worst experience ever.",
    ]:
        print(r, "→", analyze(r))
