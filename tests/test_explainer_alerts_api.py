"""Tests for the LLM explainer, alert routing and the API (no network calls)."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import demo
from src import alert_manager, llm_explainer
from src.anomaly_detector import Anomaly, AnomalyReport


@pytest.fixture
def report():
    return AnomalyReport("shop", "orders", "qc_1", anomalies=[
        Anomaly("null_rate", "email", "email: 33.0% null", "critical"),
        Anomaly("mean_drift", "amount", "amount: mean moved", "high")])


@pytest.fixture
def client(monkeypatch, tmp_path):
    bq = demo.fake_bigquery(demo.orders(100, demo.np.random.default_rng(1)), [100] * 7 + [10])
    bq.write_audit_log = MagicMock()
    bq.get_reports = MagicMock(return_value=pd.DataFrame([{"run_id": "qc_1"}]))
    monkeypatch.setattr(api_main, "BigQueryConnector", lambda *a, **k: bq)
    monkeypatch.setattr("src.data_profiler.PROFILE_STORE_DIR", str(tmp_path))
    monkeypatch.setattr(llm_explainer, "OPENAI_API_KEY", "")
    c = TestClient(api_main.app)
    c.bq = bq
    return c


def test_fallback_without_key(monkeypatch, report):
    monkeypatch.setattr(llm_explainer, "OPENAI_API_KEY", "")
    text = llm_explainer.LLMExplainer().explain(report)
    assert "CRITICAL (1 issues" in text and "email: 33.0% null" in text


def test_openai_text_is_used(monkeypatch, report):
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" model answer "))])
    openai = MagicMock()
    openai.OpenAI.return_value.chat.completions.create.return_value = reply
    monkeypatch.setitem(sys.modules, "openai", openai)
    monkeypatch.setattr(llm_explainer, "OPENAI_API_KEY", "test")
    assert llm_explainer.LLMExplainer().explain(report) == "model answer"


def test_openai_failure_falls_back(monkeypatch, report):
    openai = MagicMock()
    openai.OpenAI.side_effect = RuntimeError("down")
    monkeypatch.setitem(sys.modules, "openai", openai)
    monkeypatch.setattr(llm_explainer, "OPENAI_API_KEY", "test")
    assert "Recommended actions" in llm_explainer.LLMExplainer().explain(report)


def test_audit_log_record(monkeypatch, report):
    monkeypatch.setattr(alert_manager, "SLACK_WEBHOOK", "")
    monkeypatch.setattr(alert_manager, "ALERT_EMAIL", "")
    bq = MagicMock()
    assert alert_manager.AlertManager(bq).send_all(report, "why") == {"bigquery": True}
    record = bq.write_audit_log.call_args[0][1][0]
    assert record["critical_count"] == 1 and len(json.loads(record["anomaly_details"])) == 2


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


def test_monitor_end_to_end(client):
    r = client.post("/monitor", json={"project_id": "my-project", "dataset": "shop", "table": "orders"})
    assert r.status_code == 200
    assert "volume_drift" in [a["anomaly_type"] for a in r.json()["anomalies"]]
    client.bq.write_audit_log.assert_called_once()


def test_unsafe_names_are_rejected(client):
    r = client.post("/monitor", json={"project_id": "my-project", "dataset": "shop", "table": "x` WHERE 1=1"})
    assert r.status_code == 422
    assert client.get("/reports/shop/x'%20OR%201=1").status_code == 422


def test_reports(client):
    assert client.get("/reports/shop/orders").json() == [{"run_id": "qc_1"}]
