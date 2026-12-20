"""
c1_softmax_confidence.py - how 11 raw scores become "glass, 81% sure".

RUN:  python concepts/c1_softmax_confidence.py      (needs only numpy, no AWS, free)

THE IDEA
    The last layer of our image model gives 11 raw numbers ("logits"), one per bin.
    Softmax turns them into 11 percentages that add up to 100%.
    The biggest percentage is the answer; its size is the CONFIDENCE.
    The API Lambda calls a photo "unsure" when confidence < 0.65.
"""
import numpy as np

BINS = ["aluminium", "batteries", "cardboard", "disposable plates", "glass", "hard plastic",
        "paper", "paper towel", "polystyrene", "soft plastics", "takeaway cups"]
THRESHOLD = 0.65   # the same cut-off the API Lambda uses (CONFIDENCE_THRESHOLD)


def softmax(logits):
    """exp() makes every score positive; dividing by the total makes them add up to 1."""
    e = np.exp(logits - logits.max())      # subtracting the max keeps the numbers small (no overflow)
    return e / e.sum()


def explain(title, logits):
    probs = softmax(np.array(logits, dtype=float))
    order = np.argsort(probs)[::-1]          # biggest first
    best = order[0]
    print(f"\n=== {title} ===")
    print("raw scores (logits):", np.round(logits, 2))
    for i in order[:3]:
        print(f"  {BINS[i]:<18} {probs[i]:6.1%}  " + "#" * int(probs[i] * 60))
    print(f"  ... the other 8 bins share {probs[order[3:]].sum():.1%}")
    print(f"sum of all 11 = {probs.sum():.3f}")
    verdict = "SURE  -> just answer" if probs[best] >= THRESHOLD else "UNSURE -> save the photo to the tray"
    print(f"answer = {BINS[best]!r}, confidence = {probs[best]:.2f} -> {verdict}")


# A well-trained model looking at a photo of beer bottles: one score stands out.
explain("Strong model, photo of beer bottles",
        [0.3, -0.8, 0.1, -0.5, 4.1, 1.9, -0.2, -0.6, -1.0, 0.4, -0.3])

# Our quick 1-epoch model: all scores are almost the same, so every bin gets about 9-11%.
explain("Weak model (like our first endpoint), same photo",
        [0.02, -0.05, 0.01, 0.12, 0.03, 0.10, -0.04, 0.00, -0.08, 0.05, 0.06])

print(f"\nPure guessing among 11 bins = 1/11 = {1/11:.1%}. "
      "A confidence near 9-11% means 'I have no idea'.")
