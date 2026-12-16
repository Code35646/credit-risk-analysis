"""Expected loss and Basel IRB capital for retail exposures."""

import numpy as np
from scipy.stats import norm


def annualise_pd(pd_term, months):
    """The model predicts default at any point over the loan's life. Basel and
    IFRS 9 stage 1 need a 12-month PD. Assuming a constant hazard:
        PD_12m = 1 - (1 - PD_term) ** (12 / months)
    """
    return 1 - (1 - pd_term) ** (12 / np.maximum(months, 12))


def lgd_from_collateral(amount, price, recovery_rate=0.5, floor=0.10):
    """Loss given default for a loan secured on the item bought.

    The lender is assumed to recover `recovery_rate` of the item's original
    price after depreciation and selling costs, with a floor for workout costs.
    """
    lgd = 1 - recovery_rate * price / amount
    return np.clip(lgd, floor, 1.0)


def irb_other_retail(pd_, lgd, pd_floor=0.0005):
    """Capital requirement K per unit of exposure, Basel 'other retail' formula.

    Asset correlation falls from 16% for the safest borrowers to 3% for the
    riskiest. K is the loss at the 99.9th percentile minus expected loss.
    """
    pd_ = np.maximum(pd_, pd_floor)
    w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    r = 0.03 * w + 0.16 * (1 - w)
    k = lgd * norm.cdf((norm.ppf(pd_) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r)) - pd_ * lgd
    return k


def risk_weight(pd_, lgd):
    return 12.5 * irb_other_retail(pd_, lgd)
