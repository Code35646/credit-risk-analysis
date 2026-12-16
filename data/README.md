# Data

`CreditScoring.csv` holds 4,455 consumer loans from a Spanish lender, each marked as repaid or defaulted. It comes from Gaston Sanchez's CreditScoring repository (https://github.com/gastonstat/CreditScoring), which took it from Tomas Aluja's data mining course at the Universitat Politècnica de Catalunya.

| Column | Meaning | Coding |
|---|---|---|
| Status | Loan outcome | 1 = repaid, 2 = defaulted, 0 = unknown |
| Seniority | Years in current job | |
| Home | Home ownership | 1 rent, 2 owner, 3 private, 4 ignore, 5 parents, 6 other |
| Time | Loan term in months | |
| Age | Age in years | |
| Marital | Marital status | 1 single, 2 married, 3 widow, 4 separated, 5 divorced |
| Records | Previous arrears record | 1 no, 2 yes |
| Job | Employment type | 1 fixed, 2 part-time, 3 freelance, 4 others |
| Expenses | Monthly expenses | |
| Income | Monthly income | 99999999 = missing |
| Assets | Declared assets | 99999999 = missing |
| Debt | Existing debt | 99999999 = missing |
| Amount | Loan amount | |
| Price | Price of the item being financed | |

The source doesn't state the currency, so amounts in this project are given in the dataset's own units.
