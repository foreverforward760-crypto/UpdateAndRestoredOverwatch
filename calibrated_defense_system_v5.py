"""
Experimental state-flag mapper for the LUMINARK v5 prototype.

The returned labels are rule-based interpretations of uncalibrated softmax
scores and a placeholder trap score. They are not safety, security, dispatch,
or operational instructions.
"""


class DefenseSystemV5:
    def analyze(self, probs, entropy, trap_score):
        p7, p8, p9 = probs[7], probs[8], probs[9]

        if p8 > 0.55 and trap_score > 70:
            return {
                "state": "STAGE8_HEURISTIC_FLAG",
                "action": "MANUAL_REVIEW",
                "confidence": float(p8),
            }

        if entropy > 2.2:
            return {
                "state": "UNCERTAINTY_HIGH",
                "action": "MANUAL_REVIEW",
                "confidence": float(max(0.0, 1.0 - entropy / 3.0)),
            }

        if p9 > 0.6:
            return {
                "state": "STAGE9_HEURISTIC_FLAG",
                "action": "NO_OPERATIONAL_ACTION",
                "confidence": float(p9),
            }

        if p7 > 0.6:
            return {
                "state": "STAGE7_HEURISTIC_FLAG",
                "action": "MANUAL_REVIEW",
                "confidence": float(p7),
            }

        return {
            "state": "NO_HEURISTIC_FLAG",
            "action": "NO_OPERATIONAL_ACTION",
            "confidence": float(max(probs)),
        }
