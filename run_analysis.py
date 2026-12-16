"""Credit risk analysis: PD model, scorecard, expected loss and Basel capital.

Usage:
    python run_analysis.py

Charts go to figures/ and tables to results/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from src.data import load, NUMERIC, CATEGORICAL
from src.woe import bin_numeric, bin_categorical
from src.metrics import summary, calibration_table, ks, psi
from src.capital import annualise_pd, lgd_from_collateral, irb_other_retail

SEED = 42
IV_MIN = 0.02        # drop variables weaker than this
CORR_MAX = 0.6       # drop the weaker of any two WoE variables more correlated than this
P_MAX = 0.05         # backward elimination threshold

# Scorecard scaling: 600 points = odds of 50 good : 1 bad, odds double every 20 points
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20

# Risk grades by predicted PD over the life of the loan
GRADES = [("A", 0.00, 0.05), ("B", 0.05, 0.10), ("C", 0.10, 0.20), ("D", 0.20, 0.30),
          ("E", 0.30, 0.45), ("F", 0.45, 0.60), ("G", 0.60, 1.01)]

# LGD assumptions: recover half the item's price, minimum 10% loss
RECOVERY_RATE, LGD_FLOOR = 0.5, 0.10

FIG, RES = Path("figures"), Path("results")
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
GOOD, BAD, THIRD = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#c8c8c8"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print(f"  saved figures/{name}")


def fmt_table(df):
    return df.to_string(float_format=lambda v: f"{v:,.3f}")


# ================================================================ 1. data
print("1. Loading data")
df = load()
print(f"   {len(df):,} loans, default rate {df['default'].mean():.1%}")

train, test = train_test_split(df, test_size=0.3, stratify=df["default"],
                               random_state=SEED)
print(f"   train {len(train):,}  test {len(test):,}")

# ================================================================ 2. WoE and IV
print("2. Binning variables (training data only)")
bins = {c: bin_numeric(c, train[c], train["default"]) for c in NUMERIC}
bins.update({c: bin_categorical(c, train[c], train["default"]) for c in CATEGORICAL})

iv = pd.Series({k: b.iv for k, b in bins.items()}).sort_values(ascending=False)
woe_tables = pd.concat({k: b.table for k, b in bins.items()}, names=["variable", "bin"])
woe_tables.round(4).to_csv(RES / "woe_tables.csv")

# ================================================================ 3. variable selection + logistic regression
print("3. Logistic regression on WoE values")
candidates = [k for k in iv.index if iv[k] >= IV_MIN]
X_train = pd.DataFrame({k: bins[k].transform(train[k]) for k in candidates}, index=train.index)
X_test = pd.DataFrame({k: bins[k].transform(test[k]) for k in candidates}, index=test.index)

# Correlation filter: keep the stronger variable of any highly correlated pair
corr = X_train.corr().abs()
selected = []
for k in candidates:                     # already sorted by IV
    if all(corr.loc[k, j] < CORR_MAX for j in selected):
        selected.append(k)

# Backward elimination. With WoE inputs every coefficient should be negative
# (higher WoE = safer bin = lower PD); a positive one means the variable is
# fighting another and gets dropped.
dropped = []
while True:
    model = sm.Logit(train["default"], sm.add_constant(X_train[selected])).fit(disp=0)
    coefs, pvals = model.params.drop("const"), model.pvalues.drop("const")
    if (coefs > 0).any():
        worst = coefs.idxmax(); dropped.append((worst, "wrong sign"))
    elif pvals.max() > P_MAX:
        worst = pvals.idxmax(); dropped.append((worst, f"p = {pvals.max():.3f}"))
    else:
        break
    selected.remove(worst)

print(f"   {len(selected)} variables kept: {', '.join(selected)}")
coef_table = pd.DataFrame({"coefficient": model.params, "std_error": model.bse,
                           "z": model.tvalues, "p_value": model.pvalues})
coef_table["information_value"] = iv.reindex(coef_table.index)
coef_table.round(4).to_csv(RES / "coefficients.csv")
print(fmt_table(coef_table))

pd_train = model.predict(sm.add_constant(X_train[selected]))
pd_test = model.predict(sm.add_constant(X_test[selected]))

# ================================================================ 4. benchmark
print("4. Gradient boosting benchmark (raw variables, no binning)")


def raw_features(d):
    X = d[NUMERIC + CATEGORICAL].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                     categorical_features="from_dtype", random_state=SEED)
gbm.fit(raw_features(train), train["default"])
pd_test_gbm = gbm.predict_proba(raw_features(test))[:, 1]

validation = pd.DataFrame({
    "Logistic (train)": summary(train["default"], pd_train),
    "Logistic (test)": summary(test["default"], pd_test),
    "Gradient boosting (test)": summary(test["default"], pd_test_gbm),
}).T
validation.round(4).to_csv(RES / "validation.csv")
print(fmt_table(validation))

# ================================================================ 5. scorecard
print("5. Scorecard")
factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)
n = len(selected)
b0 = model.params["const"]

rows = []
for k in selected:
    t = bins[k].table
    pts = -(model.params[k] * t["woe"] + b0 / n) * factor + offset / n
    for label, p in pts.items():
        rows.append({"variable": k, "bin": label, "bad_rate": t.loc[label, "bad_rate"],
                     "woe": t.loc[label, "woe"], "points": int(round(p))})
scorecard = pd.DataFrame(rows)
scorecard.to_csv(RES / "scorecard.csv", index=False)


def score(d):
    total = pd.Series(0.0, index=d.index)
    for k in selected:
        pts = scorecard[scorecard["variable"] == k].set_index("bin")["points"]
        total += bins[k].labels(d[k]).map(pts).fillna(0)
    return total


train["score"], test["score"] = score(train), score(test)
stability = psi(train["score"], test["score"])
print(f"   score range {test['score'].min():.0f} to {test['score'].max():.0f}, "
      f"PSI train vs test {stability:.3f}")

# ================================================================ 6. grades, EL and capital (test portfolio)
print("6. Expected loss and capital on the test portfolio")
pf = test.copy()
pf["pd_term"] = pd_test
pf["pd_12m"] = annualise_pd(pf["pd_term"], pf["Time"])
pf["lgd"] = lgd_from_collateral(pf["Amount"], pf["Price"], RECOVERY_RATE, LGD_FLOOR)
pf["ead"] = pf["Amount"]
pf["el_12m"] = pf["pd_12m"] * pf["lgd"] * pf["ead"]
pf["el_lifetime"] = pf["pd_term"] * pf["lgd"] * pf["ead"]
pf["realised_loss"] = pf["default"] * pf["lgd"] * pf["ead"]
pf["capital"] = irb_other_retail(pf["pd_12m"], pf["lgd"]) * pf["ead"]
pf["rwa"] = 12.5 * pf["capital"]

grade_of = lambda p: next(g for g, lo, hi in GRADES if lo <= p < hi)
pf["grade"] = pf["pd_term"].apply(grade_of)

grades = pf.groupby("grade").agg(
    loans=("default", "size"), exposure=("ead", "sum"),
    predicted_pd=("pd_term", "mean"), actual_default_rate=("default", "mean"),
    avg_score=("score", "mean"), avg_lgd=("lgd", "mean"),
    el_lifetime=("el_lifetime", "sum"), realised_loss=("realised_loss", "sum"),
    el_12m=("el_12m", "sum"), capital=("capital", "sum"), rwa=("rwa", "sum"),
).reindex([g for g, _, _ in GRADES]).dropna(subset=["loans"])
grades["share_of_loans"] = grades["loans"] / grades["loans"].sum()
grades["risk_weight"] = grades["rwa"] / grades["exposure"]
grades.round(4).to_csv(RES / "risk_grades.csv")
print(fmt_table(grades[["loans", "predicted_pd", "actual_default_rate", "avg_lgd",
                        "el_lifetime", "realised_loss", "risk_weight"]]))

tot = pf[["ead", "el_12m", "el_lifetime", "realised_loss", "capital", "rwa"]].sum()
portfolio = pd.Series({
    "loans": len(pf),
    "exposure": tot["ead"],
    "average_lgd": (pf["lgd"] * pf["ead"]).sum() / tot["ead"],
    "expected_loss_lifetime": tot["el_lifetime"],
    "expected_loss_lifetime_pct": tot["el_lifetime"] / tot["ead"],
    "realised_loss": tot["realised_loss"],
    "realised_loss_pct": tot["realised_loss"] / tot["ead"],
    "expected_loss_12m": tot["el_12m"],
    "expected_loss_12m_pct": tot["el_12m"] / tot["ead"],
    "irb_capital": tot["capital"],
    "irb_capital_pct": tot["capital"] / tot["ead"],
    "risk_weighted_assets": tot["rwa"],
    "average_risk_weight": tot["rwa"] / tot["ead"],
})
portfolio.round(4).to_csv(RES / "portfolio_summary.csv", header=["value"])
print(portfolio.round(3).to_string())

# ================================================================ 7. charts
print("7. Charts")

# --- 7a. default rate by variable (training data)
show = [("Records", "Previous arrears record"), ("Seniority", "Years in current job"),
        ("FreeIncome", "Income left after costs and instalment"), ("LTV", "Loan-to-value"),
        ("Job", "Employment type"), ("Assets", "Declared assets")]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
avg = train["default"].mean()
for ax, (var, title) in zip(axes.flat, show):
    t = bins[var].table
    labels = [str(l).replace("(-inf, ", "≤ ").replace(", inf]", "+").replace("]", "")
              .replace("(", "") for l in t.index]
    if bins[var].kind == "numeric":
        labels = []
        for l in t.index:
            if l == "Missing":
                labels.append("Missing"); continue
            lo, hi = l.strip("(]").split(", ")
            fmtn = (lambda v: f"{float(v):.0%}") if var in ("LTV", "FreeIncome") else (lambda v: f"{float(v):,.0f}")
            labels.append(f"≤ {fmtn(hi)}" if lo == "-inf" else (f"> {fmtn(lo)}" if hi == "inf" else f"{fmtn(lo)} to {fmtn(hi)}"))
    ax.bar(range(len(t)), t["bad_rate"], color=GOOD, width=0.72)
    ax.axhline(avg, color=INK_2, lw=1, ls="--")
    ax.set_xticks(range(len(t)), labels, rotation=35, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(title, fontsize=10.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(0.75, t["bad_rate"].max() * 1.12))
fig.suptitle(f"Default rate by borrower characteristic (training data; dashed line = {avg:.0%} average)", x=0.01, ha="left",
             fontsize=13, fontweight="bold", color=INK)
save(fig, "01_default_rates.png")

# --- 7b. information value
fig, ax = plt.subplots(figsize=(8.5, 5.6))
order = iv.sort_values()
cols = [GOOD if k in selected else MUTED for k in order.index]
ax.barh(order.index, order.values, color=cols, height=0.68)
for x, lab in [(0.02, "weak"), (0.1, "medium"), (0.3, "strong")]:
    ax.axvline(x, color=INK_2, lw=1, ls=":")
    ax.text(x, len(order) - 0.4, f" {lab}", color=INK_2, fontsize=8.5, va="bottom")
for y, v in enumerate(order.values):
    ax.text(v + 0.005, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
ax.grid(axis="y", visible=False)
ax.set(title="Information value: how well each variable separates defaulters",
       xlabel="Information value")
ax.set_xlim(0, order.max() * 1.15)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GOOD, label="In final model"), Patch(color=MUTED, label="Not selected")],
          loc="lower right", fontsize=9)
save(fig, "02_information_value.png")

# --- 7c. ROC
fig, ax = plt.subplots(figsize=(6.4, 5.6))
for p, name, col in [(pd_test, "Logistic scorecard", GOOD), (pd_test_gbm, "Gradient boosting", BAD)]:
    fpr, tpr, _ = roc_curve(test["default"], p)
    g = 2 * np.trapezoid(tpr, fpr) - 1 if hasattr(np, "trapezoid") else 2 * np.trapz(tpr, fpr) - 1
    ax.plot(fpr, tpr, color=col, label=f"{name}  (Gini {g:.1%})")
ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
ax.text(0.62, 0.55, "Random guess", color=INK_2, fontsize=8.5, rotation=38)
ax.set(title="ROC curve on the test set", xlabel="False positive rate (good loans flagged)",
       ylabel="True positive rate (defaults caught)", xlim=(0, 1), ylim=(0, 1.01))
ax.legend(loc="lower right", fontsize=9)
save(fig, "03_roc_curve.png")

# --- 7d. score distribution
fig, ax = plt.subplots(figsize=(9, 4.8))
edges = np.arange(np.floor(test["score"].min() / 10) * 10, test["score"].max() + 10, 10)
ax.hist(test.loc[test["default"] == 0, "score"], bins=edges, color=GOOD, histtype="step",
        lw=2, label="Repaid", density=True)
ax.hist(test.loc[test["default"] == 1, "score"], bins=edges, color=BAD, histtype="step",
        lw=2, label="Defaulted", density=True)
ax.set(title="Scores of borrowers who repaid and who defaulted (test set)",
       xlabel=f"Credit score ({BASE_SCORE} = {BASE_ODDS}:1 odds, +{PDO} points doubles the odds)",
       ylabel="Share of borrowers")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 10:.0%}"))
ax.legend(loc="upper left", fontsize=9)
ax.text(0.99, 0.95, f"KS = {ks(test['default'], pd_test):.1%}", transform=ax.transAxes,
        ha="right", va="top", color=INK, fontsize=9.5)
save(fig, "04_score_distribution.png")

# --- 7e. calibration
cal = calibration_table(test["default"], pd_test)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
ax.text(0.68, 0.62, "Perfect calibration", color=INK_2, fontsize=8.5, rotation=40)
ax.plot(cal["predicted"], cal["actual"], color=GOOD, marker="o", ms=7, mec="white", mew=1.5)
ax.set(title="Predicted PD against actual default rate", xlabel="Average predicted PD (test-set deciles)",
       ylabel="Actual default rate", xlim=(0, 1), ylim=(0, 1))
for a in (ax.xaxis, ax.yaxis):
    a.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
save(fig, "05_calibration.png")

# --- 7f. risk grades: default rate, then EL and capital (two panels, one axis each)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
x = np.arange(len(grades))
ax1.bar(x, grades["actual_default_rate"], color=GOOD, width=0.65, label="Actual default rate")
ax1.plot(x, grades["predicted_pd"], color=INK, marker="o", ms=6, lw=0, label="Average predicted PD")
ax1.set_xticks(x, [f"{g}\n{int(n_)} loans" for g, n_ in zip(grades.index, grades["loans"])], fontsize=9)
ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax1.set(title="Default rate by risk grade", xlabel="Risk grade", ylabel="Default rate")
ax1.set_ylim(0, 1)
ax1.grid(axis="x", visible=False)
h, l = ax1.get_legend_handles_labels()
ax1.legend(h[::-1], l[::-1], loc="upper left", fontsize=9)

w = 0.38
el_pct = grades["el_lifetime"] / grades["exposure"]
cap_pct = grades["capital"] / grades["exposure"]
ax2.bar(x - w / 2, el_pct, w, color=BAD, label="Expected loss (lifetime)")
ax2.bar(x + w / 2, cap_pct, w, color=THIRD, label="IRB capital (unexpected loss)")
ax2.set_xticks(x, grades.index)
ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax2.set(title="Expected loss and capital, % of exposure", xlabel="Risk grade", ylabel="% of loan amount")
ax2.grid(axis="x", visible=False)
ax2.legend(loc="upper left", fontsize=9)
save(fig, "06_risk_grades.png")

print("\nDone.")
