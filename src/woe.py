"""Weight of evidence binning and information value.

WoE for a bin = ln(share of all goods in the bin / share of all bads in the bin).
Positive WoE means the bin is safer than average, negative means riskier.

Information value (IV) sums (share of goods - share of bads) * WoE across bins.
It measures how well a variable separates good and bad borrowers on its own:
under 0.02 is useless, 0.02-0.1 weak, 0.1-0.3 medium, above 0.3 strong.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SMOOTH = 0.5   # added to counts so an empty bin can't give log(0)


@dataclass
class Binning:
    name: str
    kind: str                       # "numeric" or "categorical"
    edges: list = field(default_factory=list)      # numeric bin edges
    groups: dict = field(default_factory=dict)     # category -> group label
    table: pd.DataFrame = None

    @property
    def iv(self):
        return float(self.table["iv"].sum())

    def labels(self, x):
        if self.kind == "numeric":
            lab = pd.cut(x, self.edges, include_lowest=True).astype(str)
            return lab.where(x.notna(), "Missing")
        return x.map(self.groups).fillna("Other")

    def transform(self, x):
        woe = self.table["woe"].to_dict()
        lab = self.labels(x)
        # an unseen label (e.g. missing only in the test set) gets WoE 0 = average risk
        return lab.map(woe).fillna(0.0).astype(float)


def _woe_table(labels, y, order=None):
    t = pd.crosstab(labels, y).reindex(columns=[0, 1], fill_value=0)
    t.columns = ["good", "bad"]
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    g = (t["good"] + SMOOTH) / (t["good"].sum() + SMOOTH)
    b = (t["bad"] + SMOOTH) / (t["bad"].sum() + SMOOTH)
    t["count"] = t["good"] + t["bad"]
    t["bad_rate"] = t["bad"] / t["count"]
    t["woe"] = np.log(g / b)
    t["iv"] = (g - b) * t["woe"]
    return t


def bin_numeric(name, x, y, max_bins=8, min_share=0.05):
    """Quantile bins, then merge neighbours until the bad rate is monotonic.

    Monotonic bins keep the scorecard easy to explain: e.g. more years in a
    job should never make a borrower look riskier.
    """
    present = x.notna()
    qs = np.unique(np.nanquantile(x[present], np.linspace(0, 1, max_bins + 1)))
    edges = [-np.inf] + list(qs[1:-1]) + [np.inf]

    def stats(edges):
        lab = pd.cut(x[present], edges, include_lowest=True)
        g = pd.DataFrame({"lab": lab, "y": y[present]}).groupby("lab", observed=False)["y"]
        return g.mean().values, g.size().values

    # merge bins that are too small
    while len(edges) > 2:
        rate, n = stats(edges)
        small = np.where(n < min_share * present.sum())[0]
        if len(small) == 0:
            break
        i = small[0]
        drop = i if i < len(n) - 1 else i - 1     # merge with the next bin
        edges.pop(drop + 1)

    # direction: does risk rise or fall with x?
    rate, n = stats(edges)
    direction = np.sign(np.corrcoef(np.arange(len(rate)), rate)[0, 1]) if len(rate) > 1 else 1
    while len(edges) > 2:
        rate, n = stats(edges)
        diffs = np.diff(rate) * direction
        bad = np.where(diffs < 0)[0]
        if len(bad) == 0:
            break
        edges.pop(bad[0] + 1)

    b = Binning(name, "numeric", edges=edges)
    lab = b.labels(x)
    order = [str(iv) for iv in pd.cut(pd.Series([np.nan]), edges).cat.categories] + ["Missing"]
    b.table = _woe_table(lab, y, order)
    return b


def bin_categorical(name, x, y, min_share=0.05):
    share = x.value_counts(normalize=True)
    groups = {c: (c if s >= min_share else "Other") for c, s in share.items()}
    b = Binning(name, "categorical", groups=groups)
    lab = b.labels(x)
    rate_order = y.groupby(lab).mean().sort_values().index.tolist()
    b.table = _woe_table(lab, y, rate_order)
    return b
