# Credit Risk Analysis: PD Model, Scorecard, Expected Loss and Basel Capital

A probability of default (PD) model for 4,454 real consumer loans, built the way retail banks build application scorecards. The model is then used to estimate expected loss on a loan portfolio and the regulatory capital a bank would hold against it under the Basel IRB approach.

## What's in here

```
src/data.py        loads and decodes the loan data, builds affordability and leverage ratios
src/woe.py         weight of evidence binning and information value
src/metrics.py     Gini, KS, calibration and population stability
src/capital.py     12-month PD, LGD from collateral, Basel IRB retail capital formula
run_analysis.py    runs everything and writes the charts and tables
tests/             unit tests, including a check against a Basel risk weight example
data/              the raw dataset and a description of its columns
figures/           charts produced by run_analysis.py
results/           CSV tables: WoE bins, coefficients, scorecard, validation, risk grades, portfolio summary
```

## How to run

```
pip install -r requirements.txt
python run_analysis.py
python -m pytest
```

It takes a few seconds and the results are reproducible (fixed random seed).

## Data

4,455 loans from a Spanish lender, each marked as repaid or defaulted (28.2% defaulted), with borrower details such as income, expenses, job type, years in job, assets and existing debt, plus the loan amount and the price of the item it paid for. One loan with an unknown outcome is dropped. See `data/README.md` for the source and column codes.

On top of the raw fields I built four ratios a credit analyst would look at:

| Ratio | Calculation |
|---|---|
| Loan-to-value (LTV) | loan amount / price of the item |
| Payment-to-income (PTI) | monthly instalment / monthly income |
| Free income | (income − expenses − instalment) / income |
| Debt-to-income | existing debt / monthly income |

## Method

**1. Split.** 70% of loans go to training and 30% are held back for testing, stratified so both have the same default rate. All binning and fitting uses the training set only.

**2. Weight of evidence binning.** Each numeric variable is cut into quantile bins, and neighbouring bins are merged until the default rate moves in one direction only. This keeps the scorecard explainable: more years in a job never makes someone look riskier. Each bin gets a weight of evidence, WoE = ln(% of good loans in bin / % of bad loans in bin), and each variable gets an information value (IV) that measures how well it separates defaulters on its own.

![Default rates](figures/01_default_rates.png)

The patterns are what you'd expect. Borrowers with a previous arrears record default at more than twice the rate of those without. Default rates fall steadily with years in the job and rise with LTV.

**3. Variable selection.** Variables with IV below 0.02 are dropped. Where two variables are more than 60% correlated, the weaker one goes, which removes Income and PTI because they carry the same information as Free income. Then backward elimination removes anything with p > 0.05 or with a coefficient of the wrong sign. Ten variables remain.

![Information value](figures/02_information_value.png)

**4. Logistic regression.** The model is fitted on the WoE values with statsmodels, so every coefficient comes with a standard error and p-value (`results/coefficients.csv`). All ten coefficients are negative, as they should be: a higher WoE means a safer bin.

**5. Scorecard.** The regression is converted into points per bin (`results/scorecard.csv`). The scaling is 600 points at odds of 50:1, with the odds doubling every 20 points. For example, a borrower with a previous arrears record gets 11 points for that variable against 62 for one without.

## Results

### Model performance

| | AUC | Gini | KS |
|---|---|---|---|
| Logistic scorecard, training set | 0.846 | 69.3% | 53.8% |
| Logistic scorecard, test set | 0.857 | 71.4% | 57.2% |
| Gradient boosting benchmark, test set | 0.857 | 71.4% | 57.7% |

A Gini of about 70% is strong for an application scorecard. Performance on the test set is no worse than on the training set, so the model isn't overfitting. The population stability index between the training and test score distributions is 0.010, well under the 0.1 level where a population shift starts to matter.

I also trained a gradient boosting model on the raw variables as a benchmark. It does no better than the logistic scorecard. The scorecard is far easier to explain to a credit committee or a regulator, so in this case there's nothing gained by using the more complex model.

![ROC curve](figures/03_roc_curve.png)

![Score distribution](figures/04_score_distribution.png)

![Calibration](figures/05_calibration.png)

### Risk grades, expected loss and capital

Test-set loans are put into seven grades by predicted PD. Actual default rates rise steadily from 2.7% in grade A to 74.9% in grade G, and track the predicted PDs closely. Grade C is the exception: it predicts 14.6% but only 9.3% defaulted.

For each loan:

- **EAD** (exposure at default) is the loan amount.
- **LGD** (loss given default) assumes the lender recovers 50% of the item's original price after depreciation and selling costs, with a 10% minimum loss. That gives an average LGD of 34%.
- **Expected loss** = PD × LGD × EAD.
- **Capital** uses the Basel IRB formula for "other retail" exposures. It needs a 12-month PD, so the model's PD over the life of the loan is converted assuming a constant default rate per year: PD₁₂ = 1 − (1 − PD)^(12 / term in months).

| Grade | Loans | Predicted PD | Actual default rate | Risk weight |
|---|---|---|---|---|
| A | 219 | 2.8% | 2.7% | 19% |
| B | 195 | 7.3% | 6.7% | 38% |
| C | 268 | 14.6% | 9.3% | 49% |
| D | 165 | 24.8% | 24.2% | 55% |
| E | 154 | 36.6% | 40.9% | 65% |
| F | 121 | 52.6% | 56.2% | 77% |
| G | 215 | 78.0% | 74.9% | 97% |

Across the test portfolio:

| | % of exposure |
|---|---|
| Expected loss over loan life | 12.3% |
| Actual loss (using the same LGD assumption) | 11.5% |
| 12-month expected loss | 4.5% |
| IRB capital requirement | 4.7% |
| Average risk weight | 58.7% |

Expected loss over the life of the loans comes within 0.8 percentage points of the loss that actually happened, which is a useful backtest of the PD model.

![Risk grades](figures/06_risk_grades.png)

In the right-hand chart, capital is higher than expected loss for the best grades but much lower for the worst. That's how the Basel framework is designed. Expected loss is meant to be covered by pricing and provisions, and capital only covers losses beyond that. For a grade G borrower most of the loss is already expected, so there's less left over to hold capital against.

## Limitations

- The data has no dates, so the test set is a random sample from the same period as the training set, not a later one (out-of-time validation). A real model would be tested on later loans.
- The default flag covers the whole life of the loan, not 12 months. The 12-month PD used for capital assumes defaults are spread evenly over the term, which is a simplification.
- LGD and EAD are assumptions, not modelled. There's no recovery data in the dataset, and the outstanding balance at default isn't known, so the full loan amount is used.
- The 28% default rate is far higher than a typical UK lender's. Before using the scores on a real book, the PDs would need recalibrating to that lender's long-run default rate.
- "Missing" for Free income also includes borrowers who reported zero income. They default at 57%, so treating them as their own group is sensible, but the label covers both cases.
