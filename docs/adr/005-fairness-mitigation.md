# ADR-005: Fairness mitigation with Fairlearn reductions

Status: accepted (2026-12-04).

## Context

At the cost-optimal threshold 1/6 (test set, 7 500 clients) disparate impact (DI = min/max
approval rate) is fine for sex (rules 0.91, logreg 0.98, LightGBM 0.96) but not for age group:
rules 0.59, LightGBM 0.71, logreg 0.82. Clients under 25 are approved least often. Age is not a
model input (ADR-003), so this comes through proxies (credit limit, payment history).

## Decision

- Mitigate for `age_group`, where the disparity is largest.
- `fairlearn.reductions.ExponentiatedGradient` on the logistic regression pipeline, objective
  `ErrorRate(costs={"fp": 1, "fn": 5})` so the constraint holds at our cost-optimal decisions,
  constraint `TruePositiveRateParity(difference_bound=0.01)`. Age is used only in `fit`.
  The positive label is `DEFAULT=1`, so this equalises the rejection rate among clients who
  defaulted across age groups, not the approval rate among clients who repaid (the
  "equal opportunity" metric the tab reports; that one is `FalsePositiveRateParity`).
- LightGBM as the base was rejected: 2–3.5 min to fit vs ~25 s for logreg (image build time).
- The mixture's `predict` is randomized. We use a deterministic score instead: the
  weight-averaged `predict_proba` of the base models, mapped back from the 5:1 cost-weighted
  scale to P(default) (`p / (5 − 4p)`), so the 1/6 threshold is the trained decision boundary
  and the UI slider still works. It is an approximation away from 1/6.
- Saved to `models/mitigated.joblib`, loaded with `fairness.load_mitigated()`. Not in
  `MODEL_NAMES`; only the Fairness tab uses it.

## Results (logreg base, age group, threshold 1/6, full test split)

| Constraint | DI age | DI sex | AUC |
|---|---|---|---|
| none (logreg) | 0.82 | 0.98 | 0.753 |
| DemographicParity | 0.95 | 0.97 | 0.714 |
| FalsePositiveRateParity | 0.94 | 0.98 | 0.730 |
| **TruePositiveRateParity** | **0.93** | **0.98** | **0.747** |

TruePositiveRateParity was chosen: DI well above 0.8 at the smallest accuracy cost
(−0.005 AUC vs its own logreg base; the tab compares against that base). Trade-off: overall
approval drops from ~64% to ~60%.

## Consequences

Per-group thresholds (ThresholdOptimizer) stay out (disparate treatment, ADR-003). Away from
the default threshold the mitigated score is less well calibrated, so DI can drop below 0.8;
the tab shows this as a documented accuracy–fairness trade-off.
