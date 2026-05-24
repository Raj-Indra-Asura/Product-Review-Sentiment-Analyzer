# Day 1: Your very first sentiment analyzer using Hugging Face.
# Goal: read a review, return POSITIVE/NEGATIVE + a confidence score.

from transformers import pipeline   # 1️⃣ pipeline = a ready-to-use AI shortcut

# 2️⃣ Build the analyzer.
#    First run downloads a small model (~250MB) and caches it locally.
analyzer = pipeline("sentiment-analysis")

# 3️⃣ Sample reviews to test with.
reviews = [
    "I absolutely love this product, best purchase of the year!",
    "Worst experience ever. The item broke in two days.",
    "It's fine. Nothing special, but it works.",
]

# 4️⃣ Run each review through the model and print the result.
for review in reviews:
    result = analyzer(review)[0]    # pipeline returns a list — take the first item
    label  = result["label"]        # 'POSITIVE' or 'NEGATIVE'
    score  = result["score"]        # confidence 0 → 1
    print(f"📝 {review}")
    print(f"   → {label} ({score:.2%} confident)\n")
