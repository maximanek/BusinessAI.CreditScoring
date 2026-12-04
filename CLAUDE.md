# CreditScoring prototype

Local demo app for a university course ("AI w biznesie"): a credit analyst gets a decision
(approve / reject) from expert rules and from ML models side by side, the reasons in plain
language (SHAP), a rules-vs-model comparison, and a fairness report per sex and age group.
Goal: works locally via Docker and can be demoed in 3 minutes. Prototype, not production.

## Commands

- `make check` – full gates in Docker: ruff lint + format check, pytest. Run before every push.
- `make up` – build and run the app at http://localhost:8501.
- Inside the container (or CI): `make lint`, `make test`.
- Local Python on the dev Mac is 3.9; always run gates through Docker (`make check`).

## Architecture

- `creditscoring/` – pure Python package, no Streamlit imports.
  - `data.py` – load `data/credit_card_default.csv`, feature list, sensitive attributes, split.
  - `rules.py` – expert rules baseline (readable, each rule has a Polish reason text).
  - `train.py` – trains Logistic Regression and LightGBM, saves to `models/` (run at image build).
  - `models.py` – load trained artifacts, predict probability of default.
  - `explain.py` – SHAP per application + Polish client-language reasons.
  - `evaluation.py` – AUC, precision/recall, confusion matrix, cost of errors.
  - `fairness.py` – Fairlearn metrics per group, disparate impact, mitigation.
- `app/Home.py` + `app/pages/N_Name.py` – Streamlit multipage UI, one page per tab. Pages only
  call `creditscoring`; logic lives in the package so it is testable.
- `models/` is build output (gitignored, created by `python -m creditscoring.train`).

## Domain conventions

- Target `DEFAULT` = 1 means the client defaulted. Models output P(default);
  "prawdopodobieństwo spłaty" in UI = 1 − P(default).
- `SEX`, `AGE`, `EDUCATION`, `MARRIAGE` are never model or rule inputs. They are kept only for
  the fairness audit (ADR-003). A test enforces this.
- Cost of errors: approving a defaulter costs 5, rejecting a good client costs 1 (ADR-003).
  Default decision threshold on P(default) is the cost-optimal 1/(1+5) ≈ 0.167 unless the UI
  slider changes it.
- Fixed random seed 42 everywhere; stratified 75/25 train/test split.

## Conventions

- Code, comments, commits in English. UI text in Polish.
- Smallest complete change; stdlib and installed deps first; no new dependency without need.
- Comments only for "why". Non-trivial logic gets a test.
- Architecture decisions go to `docs/adr/NNN-title.md`.
- Commits go straight to `master` (decided for this prototype). Before push: `make check`
  green, review the diff (`code-review` skill or an independent subagent), `git pull --rebase`.
- No attribution lines in commits.
