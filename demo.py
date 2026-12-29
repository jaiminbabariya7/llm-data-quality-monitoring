"""Run the whole check on synthetic data: no GCP project or API key needed.

    python demo.py

Set OPENAI_API_KEY to get the explanation from the model instead of the rules.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.anomaly_detector import AnomalyDetector
from src.data_profiler import DataProfiler
from src.llm_explainer import LLMExplainer


def fake_bigquery(df: pd.DataFrame, daily_rows: list[int]) -> SimpleNamespace:
    """Stand-in for BigQueryConnector backed by a DataFrame."""
    days = pd.date_range(end="2026-01-08", periods=len(daily_rows)).date
    return SimpleNamespace(
        get_table_schema=lambda d, t: [{"name": c, "type": str(df[c].dtype), "mode": "NULLABLE"} for c in df],
        get_row_count=lambda d, t: len(df),
        table_sample=lambda d, t, limit: df.head(limit),
        get_daily_row_counts=lambda *a, **k: pd.DataFrame({"dt": days, "row_count": daily_rows}),
    )


def orders(rows: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame({"order_id": range(rows), "amount": rng.normal(50, 5, rows),
                         "email": ["user@example.com"] * rows})


def main() -> None:
    rng = np.random.default_rng(7)
    good = orders(1000, rng)

    # Today's load is broken: prices in cents, a third of emails missing, half the rows.
    bad = orders(500, rng)
    bad["amount"] *= 100
    bad.loc[bad.index % 3 == 0, "email"] = None

    baseline = DataProfiler(fake_bigquery(good, [1000] * 7)).profile_table("shop", "orders")
    bq = fake_bigquery(bad, [1000] * 7 + [500])
    profile = DataProfiler(bq).profile_table("shop", "orders")
    report = AnomalyDetector(bq).detect(profile, baseline=baseline)

    for a in report.anomalies:
        print(f"[{a.severity.upper():8}] {a.anomaly_type:12} {a.description}")
    print("\n" + LLMExplainer().explain(report))


if __name__ == "__main__":
    main()
