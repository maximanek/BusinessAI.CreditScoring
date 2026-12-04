# Scoring kredytowy: reguły vs model

Prototype credit-scoring app: expert rules vs Logistic Regression vs LightGBM, SHAP
explanations in plain Polish, and a Fairlearn fairness audit by sex and age group.

## Run

Requires Docker Desktop. No accounts or keys.

```bash
make up
```

Open http://localhost:8501. The first build installs packages and trains the models (a few
minutes, needs internet); after that the app starts in seconds and runs offline.

Tabs: **Wniosek** (single application: rules vs model, reasons), **Porównanie** (AUC, confusion
matrices, cost of errors), **Fairness** (per sex / age group, 80% rule, Fairlearn correction),
**Wsad** (CSV batch). Demo script in Polish: `docs/demo.md`.

## Develop

```bash
make check
```

Runs ruff and pytest inside the app image. See `CLAUDE.md` for architecture and conventions,
`docs/adr/` for decisions.

## Data

*Default of Credit Card Clients* (Yeh & Lien, 2009), UCI Machine Learning Repository,
CC BY 4.0. See `data/README.md`.
