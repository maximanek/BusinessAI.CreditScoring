# ADR-003: Decision policy, sensitive attributes, cost of errors

Status: accepted (2026-12-04).

## Decision

- Two decision sources shown side by side: expert rules (baseline) and ML models.
- `SEX`, `AGE`, `EDUCATION`, `MARRIAGE` are excluded from model and rule inputs and used only
  for the fairness audit (EU AI Act high-risk, banking-law ban on special-category data).
  `MARRIAGE` and `EDUCATION` are excluded as likely proxies.
- Cost matrix: approving a client who defaults costs 5, rejecting a client who repays costs 1
  (same ratio as the German Credit documentation; the Taiwan data has none). It is an explicit,
  adjustable assumption in the UI.
- Default threshold on P(default): cost-optimal 1/(1+5) ≈ 0.167 for a calibrated model.
- Fairness: demographic parity, equal opportunity, disparate impact (80% rule) for sex and age
  groups. Mitigation via Fairlearn reductions, which need the sensitive attribute only at
  training time. Per-group thresholds (ThresholdOptimizer) would be disparate treatment, so they
  are not used.

## Consequences

Excluding sensitive attributes does not remove indirect discrimination through proxies; the
fairness tab measures outcomes per group to show it.
