# LUMINARK v5 — Prototype Notes

This version is an experimental nearest-centroid classification and centroid-update prototype. It is not a calibrated predictive or defense system.

## Current behavior

- Ten manually initialized 5D centroids.
- Weighted distance followed by softmax scoring.
- A heuristic update routine that changes centroids when a target stage is supplied directly to the Python engine.
- Fixed weights and fixed temperature; these are not trained in the current implementation.
- A synthetic training script that uses independent random input vectors and random stage labels.
- API trap score is a fixed placeholder; API does not accept training labels.
- Defense outputs are non-directive review flags only.

## Run locally

```bash
pip install -r requirements_v5.txt
LUMINARK_ALLOW_INSECURE_LOCAL=true uvicorn api_v5:app --host 127.0.0.1 --port 8000
```

For network use, configure LUMINARK_API_KEY and do not enable LUMINARK_ALLOW_INSECURE_LOCAL.

## Synthetic demonstration

```bash
python training_loop_v5.py
```

This script uses random labels and random feature vectors. It demonstrates the update code only; it cannot establish useful predictive performance.

## Limitations

No real-world validation, calibration, external data integration, or operational defense suitability is established. Do not use the returned stage or flag as a safety, dispatch, security, or infrastructure decision.