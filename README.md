# LUMINARK Overwatch – UpdateAndRestoredOverwatch

**Meridian Axiom Alignment Technologies**
*LUMINARK v5 – Adaptive Calibrated SAP Intelligence*

---

## What This Repository Contains

This repository holds the **LUMINARK v5** production codebase — a fully adaptive, self-calibrating implementation of the **Stanfield Axiom of Perpetuity (SAP)** framework applied to intelligent defense and monitoring systems.

v5 is a major architectural upgrade: fixed centroids and hard thresholds have been replaced with **learned geometry**, **online centroid adaptation**, and **probabilistic defense logic** driven by the five-dimensional NSDT engine (Complexity, Stability, Tension, Adaptability, Coherence).

---

## Architecture

```
NSDT Input (5D vector)
        │
        ▼
SAPLearnedParameters       ← trainable centroids, weights, temperature
        │
        ▼
CalibratedDistanceModel    ← weighted normalized distance in metric space
        │
        ▼
SAPCalibrationEngine       ← softmin probabilities + online gradient update
        │
        ▼
DefenseSystemV5            ← probabilistic state classification + action
        │
        ▼
FastAPI /analyze endpoint  ← returns stage, probs, entropy, defense action
```

---

## File Reference

| File | Purpose |
|---|---|
| `sap_learned_parameters.py` | Trainable centroids, weights, temperature with projection constraints |
| `calibrated_distance_model.py` | Weighted normalized distance metric |
| `sap_calibration_engine.py` | Core inference engine + online learning loop |
| `calibrated_defense_system_v5.py` | Probabilistic defense state machine |
| `calibration_loss.py` | Cross-entropy + geometric separation regularization |
| `training_loop_v5.py` | Offline/online hybrid training script |
| `api_v5.py` | FastAPI server — `/analyze` and `/health` endpoints |
| `requirements_v5.txt` | Python dependencies |
| `README_v5.md` | Deployment and environment variable reference |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements_v5.txt

# Run the API server
uvicorn api_v5:app --host 0.0.0.0 --port 8000

# Run training loop (optional)
python training_loop_v5.py
```

---

## API Usage

### POST `/analyze`

```json
{
  "system_id": "node-001",
  "nsdt": [5.2, 4.1, 6.3, 3.8, 7.0],
  "true_stage": 6
}
```

**Response:**
```json
{
  "system_id": "node-001",
  "expected_stage": 5.8821,
  "dominant_stage": 6,
  "entropy": 1.2043,
  "trap_score": 50.0,
  "probabilities": {"0": 0.01, "1": 0.02, ...},
  "defense": {
    "state": "NORMAL",
    "action": "NONE",
    "confidence": 0.74
  },
  "temperature": 0.5
}
```

Providing `true_stage` triggers an **online learning update** — centroids adapt toward the observed data point in real time.

### GET `/health`
```json
{"status": "ok", "version": "5.0.0"}
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LUMINARK_LEARNING_RATE` | `0.01` | Centroid gradient update step size |

---

## Defense States

| State | Condition | Action |
|---|---|---|
| `CRITICAL` | p(stage 8) > 0.55 AND trap_score > 70 | INTERVENE |
| `UNCERTAIN` | entropy > 2.2 | HOLD |
| `STABLE_HIGH_FLOW` | p(stage 9) > 0.6 | ALLOW |
| `INSTABILITY` | p(stage 7) > 0.6 | DAMPEN |
| `NORMAL` | default | NONE |

---

## Stability Guarantees

- Centroids are clamped to **[0, 10]** after every update
- Weights are kept **strictly positive** (min 0.1)
- Minimum centroid separation enforced — prevents representational collapse
- Geometric regularization penalty in `calibration_loss.py` resists divergence

---

## Roadmap

- **v6 (Bayesian SAP):** Replace point estimates with full posterior distributions; propagate uncertainty through time
- **v6.1:** Multi-node federation — distributed centroid consensus across LUMINARK nodes

---

## About

Built by **Meridian Axiom Alignment Technologies** under the LUMINARK brand.
The SAP (Stanfield Axiom of Perpetuity) framework is a proprietary 10-stage model for system state classification and adaptive defense, unified by the five-dimensional NSDT analysis engine.
