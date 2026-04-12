# LUMINARK v5 – Adaptive Calibrated Intelligence

## Overview
v5 replaces fixed geometry with **learned centroids, weights, and temperature**. The system adapts online to data while maintaining stability constraints.

## Key Files
- `sap_learned_parameters.py` – trainable parameters with projection constraints
- `calibrated_distance_model.py` – weighted normalised distance
- `sap_calibration_engine.py` – core learning and inference
- `calibrated_defense_system_v5.py` – probability‑based defense
- `calibration_loss.py` – cross‑entropy + geometric regularisation
- `training_loop_v5.py` – example offline/online training
- `api_v5.py` – FastAPI server

## Running the API
```bash
pip install -r requirements_v5.txt
uvicorn api_v5:app --host 0.0.0.0 --port 8000
```

## Training
Run `python training_loop_v5.py` to see online learning in action.

## Environment Variables
- `LUMINARK_LEARNING_RATE` – step size for centroid updates (default 0.01)

## Stability Guarantees
- Centroids clamped to [0,10]
- Weights positive
- Minimum separation enforced to prevent collapse

## Next Step: v6 (Bayesian SAP)
- Replace point estimates with full posterior distributions over stages
- Propagate uncertainty through time
