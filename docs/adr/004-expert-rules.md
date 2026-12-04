# ADR-004: Expert rules baseline

Status: accepted (2026-12-04).

## Context

The analyst compares an ML decision with a readable rule-based one (ADR-003). Rules may use only
repayment history, debt and the credit limit (no sex, age, education, marriage). The data has
no income column (ADR-002), so the credit limit stands in for it.

## Decision

Four rules in `creditscoring/rules.py`. An application is approved only if no rule fails; each
failed rule gives the client its reason. `rules_score` = weighted share of failed rules (0..1),
used for the rules' AUC.

| id | fails when | weight | reason (client) |
|---|---|---|---|
| `delay_2m` | max of `PAY_1..PAY_6` ≥ 2 | 3 | Opóźnienie w spłacie co najmniej 2 miesiące w ostatnim półroczu |
| `current_delay` | `PAY_1` ≥ 1 | 2 | Zaległość w spłacie w ostatnim miesiącu |
| `high_utilization` | `BILL_AMT1 / LIMIT_BAL` > 0.9 | 1 | Wykorzystanie limitu karty powyżej 90% |
| `low_limit` | `LIMIT_BAL` < 50 000 NT$ | 1 | Niski limit kredytowy (poniżej 50 000 NT$), co wskazuje na niskie dochody |

Calibrated on the training split (default rate 22%): delay rules mark 23–28% of clients with a
~50% default rate; utilization > 0.9 and limit < 50k each mark 14–20% with 27–37%. Together the
rules reject ~51% of applicants, and the approved ones default at ~10%; expected cost per
applicant 0.58 vs 0.78 for rejecting everyone (cost matrix 5:1). Test AUC ≈ 0.73, below
logistic regression (≈ 0.75) and LightGBM (≈ 0.78).

## Rejected

- Low repayment ratio (paid / billed < 5%): flags 32% of clients for little gain in AUC.
- Count of delayed months: duplicates `delay_2m`.

## Consequences

Rules are coarse (few score levels), so their AUC is capped; that is the point of the
comparison. Thresholds are fixed in code, not tuned in the UI.
