# ADR-002: Dataset – Taiwan Default of Credit Card Clients

Status: accepted (2026-12-04).

## Context

The spec suggests German Credit (UCI) or Give Me Some Credit (Kaggle). The fairness tab needs
sex and age groups, and the demo must run with no accounts.

## Decision

Use *Default of Credit Card Clients* (UCI 350): 30 000 clients, sex and age recorded directly,
CC BY 4.0, vendored as CSV in `data/`.

## Rejected

- Statlog German Credit: 1 000 rows (1994); sex cannot be recovered from the combined
  "personal status and sex" field (Grömping 2019, South German Credit), so a per-sex fairness
  report on it would be invalid.
- Give Me Some Credit, Home Credit: need a Kaggle account; Give Me Some Credit has no sex.

## Consequences

- Records are existing card holders with 6 months of history, not new loan applications. The
  application form asks for credit limit, recent repayment status, bills and payments.
- No income column: rules use credit limit as an income proxy and bill/limit as utilisation.
