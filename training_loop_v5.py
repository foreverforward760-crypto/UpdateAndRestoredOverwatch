"""
Synthetic training-loop demonstration only.

Each input vector and its target stage are generated independently at random.
This is useful for exercising the update code, but it cannot train a meaningful
classifier or establish predictive performance on real-world data.
"""

from sap_calibration_engine import SAPCalibrationEngine
import random


def synthetic_sample():
    """Return an independent random 5D vector and random stage label."""
    x = [random.uniform(0, 10) for _ in range(5)]
    y = random.randint(0, 9)
    return x, y


def run_synthetic_demo(steps: int = 5000) -> SAPCalibrationEngine:
    engine = SAPCalibrationEngine(lr=0.02)
    for step in range(steps):
        x, y = synthetic_sample()
        out = engine.forward(x)
        engine.update(x, y)
        if step % 500 == 0:
            print(
                f"synthetic step={step} expected_stage={out['expected_stage']:.3f} "
                f"entropy={out['entropy']:.3f}"
            )
    print("Synthetic random-label demonstration complete; no predictive validation.")
    return engine


if __name__ == "__main__":
    run_synthetic_demo()
