"""
c5_referee.py - the quality gate: should the new model replace the live one?

RUN:  python concepts/c5_referee.py      (from the recycling_mlops folder; no AWS calls, free)

THE IDEA
    The pipeline's referee step (scripts/compare_model_metrics.py) compares two numbers:
        candidate = exam accuracy of the model that was just retrained
        current   = exam accuracy of the model that is live today (current_metrics.json)
    should_deploy = 1 only if candidate > current + MIN_DELTA, else 0.
    This demo imports the referee's own metric_value() and replays the decision.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from compare_model_metrics import metric_value   # the real helper from the pipeline


def referee(candidate_card, current_card, min_delta=0.0):
    candidate = metric_value(candidate_card, "accuracy")
    current = metric_value(current_card, "accuracy")
    current_for_compare = current if current is not None else -1.0   # no live model yet -> -1
    should_deploy = int(candidate > current_for_compare + min_delta)
    return current, candidate, should_deploy


cases = [
    ("my real retraining run", {"accuracy": 0.50}, {"accuracy": 0.4375}, 0.0),
    ("new model is worse", {"accuracy": 0.42}, {"accuracy": 0.4375}, 0.0),
    ("exactly the same score", {"accuracy": 0.4375}, {"accuracy": 0.4375}, 0.0),
    ("no live model yet", {"accuracy": 0.30}, {}, 0.0),
    ("tiny gain, MIN_DELTA 0.01", {"accuracy": 0.445}, {"accuracy": 0.4375}, 0.01),
    ("score stored as {value: x}", {"accuracy": {"value": 0.61}}, {"accuracy": 0.50}, 0.0),
]
print(f"{'case':<28}{'live':>8}{'new':>8}   verdict")
for name, cand, cur, delta in cases:
    current, candidate, deploy = referee(cand, cur, delta)
    live = "none" if current is None else f"{current:.4f}"
    verdict = "1 -> swap in the new model" if deploy else "0 -> keep the live model"
    print(f"{name:<28}{live:>8}{candidate:>8.4f}   {verdict}")
