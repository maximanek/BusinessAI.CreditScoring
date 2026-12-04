# ADR-001: Stack for the prototype

Status: accepted (2026-12-04). Supersedes the "ADR-001" proposal in the research doc
(FastAPI + PostgreSQL + MLflow + EBM + DiCE + Docker Compose).

## Context

The deliverable is a prototype demoed live from a laptop the next day. The team spec fixes the
stack: Python, Streamlit multipage, scikit-learn, LightGBM, SHAP, Fairlearn. No public link is
needed; it must run locally with no accounts.

## Decision

- One Streamlit app in one Docker container (`docker compose up`).
- Models: Logistic Regression (scikit-learn) and LightGBM; trained by a script at image build.
- Explanations: SHAP. Fairness: Fairlearn (metrics + mitigation).
- Client-language reasons are templated text, no LLM (no keys, deterministic for the demo).
- Gates: ruff + pytest, run in the container (`make check`) and in GitHub Actions.

## Consequences

- No API, database, decision log or model registry: the AI Act / banking-law features from the
  research doc (audit log, appeals, analyst queue) are out of scope for the prototype.
- EBM and DiCE are dropped; SHAP on LightGBM gives post-hoc, approximate explanations, which
  we state on the explanation screen.
