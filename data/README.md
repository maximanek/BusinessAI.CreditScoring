# Data

`credit_card_default.csv` – *Default of Credit Card Clients*, Taiwan, April–September 2005,
30 000 clients, 22.1% default rate.

- Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- License: CC BY 4.0. Citation: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data
  mining techniques for the predictive accuracy of probability of default of credit card
  clients. Expert Systems with Applications, 36(2), 2473–2480.
- Converted from the original `.xls` with pandas; only changes: header row taken from the
  second sheet row, `default payment next month` renamed to `DEFAULT`, `PAY_0` renamed to
  `PAY_1` (so `PAY_1..PAY_6` line up with `BILL_AMT1..6` and `PAY_AMT1..6`).

| Column | Meaning |
|---|---|
| `LIMIT_BAL` | credit limit (NT$), includes family/supplementary credit |
| `SEX` | 1 = male, 2 = female (audit only) |
| `EDUCATION` | 1 graduate school, 2 university, 3 high school, 4 others, 0/5/6 unknown (audit only) |
| `MARRIAGE` | 1 married, 2 single, 3 others, 0 unknown (audit only) |
| `AGE` | years (audit only) |
| `PAY_1..PAY_6` | repayment status Sep..Apr: -2 no consumption, -1 paid in full, 0 revolving, 1..9 months of delay |
| `BILL_AMT1..6` | bill statement amount Sep..Apr (NT$) |
| `PAY_AMT1..6` | amount paid Sep..Apr (NT$) |
| `DEFAULT` | 1 = defaulted next month |
