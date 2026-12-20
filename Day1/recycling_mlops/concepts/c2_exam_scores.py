"""
c2_exam_scores.py - a fair exam: fixed-seed split, accuracy and macro F1.

RUN:  python concepts/c2_exam_scores.py      (needs only numpy, no AWS, free)

THE IDEA
    1. train.py keeps 20% of the photos aside as an "exam" the model never learns from.
       A fixed seed (42) makes the split identical in every run, so the first model and
       every retrained model sit the SAME exam - otherwise comparing their scores is unfair.
    2. Accuracy = share of exam photos answered correctly.
       Macro F1 = a score for each bin, then the average, so one terrible bin can't hide.
"""
import numpy as np


def exam_ids(n_photos, seed, test_size=0.2):
    """Shuffle photo numbers with a seed and keep the first 20% as the exam."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_photos)
    return sorted(shuffled[: int(n_photos * test_size)].tolist())


print("=== 1. The seed fixes the exam ===")
print("run 1, seed 42 :", exam_ids(20, seed=42))
print("run 2, seed 42 :", exam_ids(20, seed=42), "<- same 4 photos again")
print("run 3, seed 7  :", exam_ids(20, seed=7), "<- a different exam")


def macro_f1_score(predictions, labels, num_labels):
    """Copied from scripts/train.py: F1 per bin, then the plain average."""
    scores = []
    for label_id in range(num_labels):
        tp = np.sum((predictions == label_id) & (labels == label_id))
        fp = np.sum((predictions == label_id) & (labels != label_id))
        fn = np.sum((predictions != label_id) & (labels == label_id))
        if np.sum(labels == label_id) == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores)) if scores else 0.0


print("\n=== 2. Accuracy vs macro F1 (3 bins: 0=glass, 1=paper, 2=batteries) ===")
# 10 exam photos: 4 glass, 4 paper, 2 batteries. The model never says "batteries".
labels      = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
predictions = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
accuracy = np.mean(predictions == labels)
print("true      :", labels.tolist())
print("predicted :", predictions.tolist())
print(f"accuracy  = {accuracy:.2f}   (8 of 10 right - looks fine)")
print(f"macro F1  = {macro_f1_score(predictions, labels, 3):.2f}   (batteries scores 0, which pulls the average down)")
