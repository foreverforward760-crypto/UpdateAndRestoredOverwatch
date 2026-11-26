"""
LUMINARK v5 API – Adaptive, learnable, calibrated.
Uses the SAPCalibrationEngine for inference and online learning.
"""

import os
import math
import secrets
import numpy as np
from typing import Optional
from fastapi import FastAPI, HTTPException, Header, Request, Depends
from pydantic import BaseModel, Field, validator

from sap_calibration_engine import SAPCalibrationEngine
from calibrated_defense_system_v5 import DefenseSystemV5

# Configuration
LEARNING_RATE = float(os.getenv("LUMINARK_LEARNING_RATE", "0.01"))
LUMINARK_API_KEY = os.getenv("LUMINARK_API_KEY")
LUMINARK_ALLOW_INSECURE_LOCAL = os.getenv("LUMINARK_ALLOW_INSECURE_LOCAL", "").lower() == "true"

# Global engine and defense
engine = SAPCalibrationEngine(lr=LEARNING_RATE)
defense = DefenseSystemV5()

app = FastAPI(title="LUMINARK v5 Prototype", description="Experimental SAP nearest-centroid classification prototype; not an operational defense system.", version="5.0.0")

class NSDTInput(BaseModel):
    system_id: str = Field(..., min_length=1, max_length=128)
    nsdt: list[float] = Field(..., min_length=5, max_length=5)

    @validator('nsdt')
    def validate_nsdt(cls, v):
        for i, val in enumerate(v):
            if not isinstance(val, (int, float)):
                raise ValueError(f"nsdt[{i}] must be a number")
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"nsdt[{i}] is NaN or Inf")
            if val < 0.0 or val > 10.0:
                raise ValueError(f"nsdt[{i}] out of range 0-10")
        return v

def require_api_key(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
):
    if LUMINARK_API_KEY:
        if not x_api_key or not secrets.compare_digest(x_api_key, LUMINARK_API_KEY):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        return

    client_host = request.client.host if request.client else ""
    if LUMINARK_ALLOW_INSECURE_LOCAL and client_host in {"127.0.0.1", "::1", "localhost", "testclient"}:
        return

    raise HTTPException(
        status_code=503,
        detail="API authentication is not configured. Set LUMINARK_API_KEY; local development may explicitly enable LUMINARK_ALLOW_INSECURE_LOCAL.",
    )


@app.post("/analyze", dependencies=[Depends(require_api_key)])
def analyze(inp: NSDTInput):
    out = engine.forward(inp.nsdt)
    probs = out["probs"]
    expected = out["expected_stage"]
    entropy = out["entropy"]

    # Compute trap score manually (using the same logistic model as before)
    # For brevity, we approximate here; full version would use the logistic formula.
    trap_score = 50.0  # placeholder

    defense_out = defense.analyze(probs, entropy, trap_score)

    return {
        "system_id": inp.system_id,
        "expected_stage": round(expected, 4),
        "dominant_stage": int(np.argmax(probs)),
        "entropy": round(entropy, 4),
        "trap_score": trap_score,
        "probabilities": {str(i): float(p) for i, p in enumerate(probs)},
        "defense": defense_out,
        "temperature": engine.params.temperature,
        "trap_score_is_placeholder": True,
        "analysis_notice": "Prototype only. Probabilities are softmax scores over hand-set centroids, not calibrated risk probabilities. Trap score is a fixed placeholder. Defense outputs are non-directive heuristic flags, not operational recommendations.",
    }

@app.get("/health")
def health():
    return {"status": "ok", "version": "5.0.0"}
