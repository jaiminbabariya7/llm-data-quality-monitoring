# LLM-Powered Data Quality Monitoring

[![tests](https://github.com/jaiminbabariya7/llm-data-quality-monitoring/actions/workflows/tests.yml/badge.svg)](https://github.com/jaiminbabariya7/llm-data-quality-monitoring/actions/workflows/tests.yml)

An LLM-powered data quality monitoring system that profiles **BigQuery** tables, detects **statistical anomalies**, and uses an **OpenAI** model (`gpt-4o-mini` by default, configurable via `LLM_MODEL`) to generate plain-English explanations of the issues it finds - served through a **FastAPI** API and orchestrated by **Apache Airflow**.

> Built on synthetic / sample data for portfolio demonstration. No real company or customer data.

## Try it in one minute

No GCP project or API key needed. The demo checks a synthetic table whose latest load is broken:

```bash
pip install -r requirements.txt
python demo.py
```

![Demo output listing four detected anomalies and a rule-based summary](docs/images/demo.png)

Set `OPENAI_API_KEY` to have the model explain the findings; without it, a rule-based summary is printed.

## Architecture

```
BigQuery tables
      |
      v
data_profiler.py      column stats: nulls, uniqueness, min/max, distributions, freshness
      |
      v
anomaly_detector.py   statistical anomalies (null rates / z-score + IQR outliers / mean drift / daily volume drift / schema changes)
      |
      v
llm_explainer.py      OpenAI (rule-based fallback) -> plain-English "what changed and why it matters"
      |
      +--> api/main.py        FastAPI service (POST /monitor, GET /reports/{dataset}/{table}, GET /health)
      |
      +--> alert_manager.py   quality alerts + human-readable summaries
      |
      v
dags/quality_monitor_dag.py   Airflow DAG: scheduled daily quality run + alerting
```

## Components

| Module | Responsibility |
| --- | --- |
| `src/bigquery_connector.py` | Connects to BigQuery and pulls table data / metadata |
| `src/data_profiler.py` | Profiles tables - null %, uniqueness, ranges, distributions, freshness; saves each profile as the baseline for the next run |
| `src/anomaly_detector.py` | Runs the checks below against the previous profile and the daily row-count history |
| `src/llm_explainer.py` | Sends anomalies to an OpenAI model for concise, business-readable explanations; falls back to rule-based summaries if the API is unavailable |
| `src/alert_manager.py` | Formats and dispatches data-quality alerts |
| `api/main.py`, `api/schemas.py` | FastAPI service + request/response models |
| `dags/quality_monitor_dag.py` | Airflow DAG that schedules the daily monitoring run |
| `tests/` | 33 tests: profiler, profile store, every anomaly check, LLM fallback, audit log and API (BigQuery and OpenAI mocked) |

## Anomaly Checks

| Check | Rule | Severity |
| --- | --- | --- |
| Null rate | > 5% warning, > 20% critical | medium / critical |
| Z-score outlier | column min or max more than 3 standard deviations from the mean | medium |
| IQR outlier | values outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] | low |
| Mean drift | column mean moved more than 3 baseline standard deviations since the previous run | high |
| Volume drift | latest day's row count (by `date_column`, default `created_at`) > 30% below the previous days' average (critical) or > 2x above it (high, possible duplication) | critical / high |
| Schema change | column added (medium) or removed (critical) since the previous run | medium / critical |

Mean drift and schema checks compare against the previous profile, stored as JSON in `PROFILE_STORE_DIR` (default `profiles/`). On the first run there is no baseline, so those two checks are skipped.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 |
| Warehouse | Google BigQuery |
| LLM | OpenAI (`gpt-4o-mini` default, configurable) + rule-based fallback |
| API | FastAPI |
| Orchestration | Apache Airflow |
| Packaging | Docker + docker-compose |
| Practices | MLOps, data quality, anomaly detection |

## Getting Started

```bash
# 1. Clone
git clone https://github.com/jaiminbabariya7/llm-data-quality-monitoring.git
cd llm-data-quality-monitoring

# 2. Install
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# Fill in GCP_PROJECT_ID, BigQuery dataset, and OPENAI_API_KEY

# 4. Run the API
uvicorn api.main:app --reload --env-file .env

# 5. Or run the full stack with Docker
docker compose -f docker/docker-compose.yml up --build

# 6. Run tests
pytest tests/ -v
```

Example request:

```bash
curl -X POST localhost:8000/monitor -H "Content-Type: application/json" \
  -d '{"project_id": "my-project", "dataset": "ecommerce", "table": "orders"}'
```

## Screenshots

These come from local runs on the synthetic demo data, with an in-memory stand-in for BigQuery and no OpenAI key, so the explanation shown is the rule-based one.

**API docs** (`/docs`)

![FastAPI docs page listing the health, monitor and reports endpoints](docs/images/api-docs.png)

**Response from `POST /monitor`**

![JSON response with four anomalies, two of them critical](docs/images/monitor-response.png)

**Test run**

![33 tests passing](docs/images/tests.png)

## Design notes

- **The checks are deterministic; the LLM only explains.** Whether something is an anomaly never depends on a model.
- **The LLM is optional.** If the call fails or no key is set, a rule-based summary is used, so alerts still go out.
- **Dataset, table and column names are validated** before they are placed in SQL, because BigQuery cannot bind identifiers as parameters.

## Known limitations

- Column statistics use a 10% table sample, so they are estimates, and very small tables may return few rows.
- The API has no authentication; put it behind a gateway or IAM before exposing it.
- The `dq_audit_log` table must already exist in the monitored dataset.

## Skills Demonstrated

Python | Google BigQuery | Data Profiling | Statistical Anomaly Detection | OpenAI API / LLM | FastAPI | Apache Airflow | Docker | MLOps | Data Quality
