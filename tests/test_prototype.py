import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from fastapi import HTTPException
from starlette.requests import Request

import api_v5
from sap_calibration_engine import SAPCalibrationEngine
from calibrated_defense_system_v5 import DefenseSystemV5


def make_request(host: str) -> Request:
    return Request({
        "type": "http", "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/analyze", "raw_path": b"/analyze",
        "query_string": b"", "headers": [], "client": (host, 1234),
        "server": ("localhost", 8000),
    })


def test_api_requires_key_outside_explicit_loopback_mode(monkeypatch):
    monkeypatch.setattr(api_v5, "LUMINARK_API_KEY", None)
    monkeypatch.setattr(api_v5, "LUMINARK_ALLOW_INSECURE_LOCAL", False)
    with pytest.raises(HTTPException) as exc:
        api_v5.require_api_key(make_request("127.0.0.1"), None)
    assert exc.value.status_code == 503


def test_api_key_is_checked(monkeypatch):
    monkeypatch.setattr(api_v5, "LUMINARK_API_KEY", "secret")
    monkeypatch.setattr(api_v5, "LUMINARK_ALLOW_INSECURE_LOCAL", False)
    with pytest.raises(HTTPException) as exc:
        api_v5.require_api_key(make_request("203.0.113.10"), "wrong")
    assert exc.value.status_code == 401
    assert api_v5.require_api_key(make_request("203.0.113.10"), "secret") is None


def test_api_model_does_not_accept_online_training_label():
    assert "true_stage" not in api_v5.NSDTInput.model_fields


def test_engine_returns_normalized_ten_stage_scores():
    engine = SAPCalibrationEngine()
    result = engine.forward([5, 5, 5, 5, 5])
    assert len(result["probs"]) == 10
    assert np.isclose(float(np.sum(result["probs"])), 1.0)
    assert 0 <= result["expected_stage"] <= 9


def test_centroid_update_does_not_claim_to_train_weights_or_temperature():
    engine = SAPCalibrationEngine()
    weights = engine.params.weights.copy()
    temperature = engine.params.temperature
    engine.update([5, 5, 5, 5, 5], 4)
    assert np.array_equal(engine.params.weights, weights)
    assert engine.params.temperature == temperature


def test_defense_outputs_are_non_directive():
    system = DefenseSystemV5()
    result = system.analyze(np.array([0.01]*7 + [0.1, 0.1, 0.73]), 1.0, 50.0)
    assert result["action"] in {"MANUAL_REVIEW", "NO_OPERATIONAL_ACTION"}
    assert result["action"] not in {"ALLOW", "INTERVENE", "DAMPEN", "HOLD"}
