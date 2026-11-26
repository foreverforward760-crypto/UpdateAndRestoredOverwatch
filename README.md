# LUMINARK Overwatch v5 — Experimental Calibration Prototype

## Concept and provenance

This repository explores an application of the owner's SAP / 0-9-0 framework to a rule-based state-classification and review workflow. The project owner states that the underlying concepts originated with him; AI systems generated the code and suggested implementation mechanisms.

## What the code actually does

- Initializes ten manually specified 5D centroids.
- Computes weighted distances and softmax scores over those centroids.
- Provides a heuristic centroid-update function when a target stage is supplied to the Python engine.
- Includes a synthetic training demonstration that generates random 5D vectors and independent random stage labels.
- Exposes an inference API with an API-key requirement, or an explicit loopback-only development mode.
- Returns non-directive heuristic flags such as MANUAL_REVIEW and NO_OPERATIONAL_ACTION.

## Important implementation limitations

- The training script uses random inputs and random labels that are independent of one another. It is a code-path demonstration, not meaningful model training.
- The current update function adjusts centroids only. The weights and softmax temperature remain fixed; they are not calibrated or learned by the current training loop.
- The centroid-separation routine uses random perturbations when centroids are close. It is not a mathematical stability guarantee.
- The API trap score is a constant placeholder of 50.0.
- The API does not accept a caller-supplied true_stage label and does not perform online updates from API requests.
- The API scores are not calibrated probabilities and have not been validated against real-world outcomes.
- The state labels are not validated defense, safety, security, logistics, or operational decisions.
- No live sensor, carrier, infrastructure, or external data integration is established.

## API security

Set LUMINARK_API_KEY for networked use. Without it, protected requests are rejected unless LUMINARK_ALLOW_INSECURE_LOCAL=true and the request originates from loopback. Do not expose the local-development mode to a network.

Example local-only development:

```bash
LUMINARK_ALLOW_INSECURE_LOCAL=true uvicorn api_v5:app --host 127.0.0.1 --port 8000
```

Example networked configuration:

```bash
LUMINARK_API_KEY=<strong-secret> uvicorn api_v5:app --host 0.0.0.0 --port 8000
```

## Tests

```bash
pip install -r requirements_v5.txt pytest
pytest tests -q
```

Tests cover selected API authentication behavior, score normalization, fixed parameters, and non-directive output labels. They do not establish predictive accuracy or production readiness.