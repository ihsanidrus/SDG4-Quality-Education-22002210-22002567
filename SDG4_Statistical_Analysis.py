"""KIE4033 SDG 4: statistical analysis, 2016–2025."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(ROOT / "completion_school_state.csv")
assert not df.isna().any().any()
assert not df.duplicated(["state", "stage", "sex", "date"]).any()
df["year"] = pd.to_datetime(df["date"]).dt.year
df = df[df.year.between(2016, 2025)].copy()
state = df[df.state != "Malaysia"].copy()
both = state[state.sex == "both"].copy()
stages = ["primary", "secondary_lower", "secondary_upper"]
labels = ["Primary", "Lower secondary", "Upper secondary"]
A = both.groupby(["state", "stage"]).completion.mean().unstack()[stages]
G = state[state.sex.isin(["female", "male"])].groupby(["state", "sex"]).completion.mean().unstack()
upper = both[both.stage == "secondary_upper"].copy()
upper["period"] = np.where(upper.year <= 2020, "2016-2020", "2021-2025")
U = upper.groupby(["state", "period"]).completion.mean().unstack()
assert len(A) == len(G) == len(U) == 16
assert not any(x.isna().any().any() for x in (A, G, U))
results = []

# 4.1 Paired t-test (RQ3)
G["difference"] = G.female - G.male
g = G.difference
n = len(g)
t = stats.ttest_rel(G.female, G.male)
ci = stats.t.interval(.95, df=n-1, loc=g.mean(), scale=stats.sem(g))
print("\n4.1 Paired sample t-test")
print("Female mean:", G.female.mean(), "Male mean:", G.male.mean())
print("Mean difference:", g.mean(), "SD:", g.std())
print("Shapiro-Wilk p:", stats.shapiro(g).pvalue)
print("Manual t:", g.mean() / (g.std()/np.sqrt(n)), "df:", n-1)
print("t:", t.statistic, "p:", t.pvalue, "95% CI:", ci)
print("Positive differences:", (g > 0).sum())
results.append(["Gender", "Paired t-test", t.statistic, t.pvalue])
G.to_csv(OUT / "gender_means.csv")

# 4.2 Wilcoxon signed-rank (RQ4)
U["difference"] = U["2021-2025"] - U["2016-2020"]
d = U.difference
w = stats.wilcoxon(d, method="exact")
ranks = U.loc[d != 0].copy()
ranks["absolute_difference"] = ranks.difference.abs()
ranks["rank"] = ranks.absolute_difference.rank(method="average")
wp = ranks.loc[ranks.difference > 0, "rank"].sum()
wm = ranks.loc[ranks.difference < 0, "rank"].sum()
print("\n4.2 Wilcoxon signed-rank")
print("Period means:", U[["2016-2020", "2021-2025"]].mean())
print("Mean change:", d.mean(), "Median change:", d.median())
print("Skewness:", d.skew(), "Shapiro-Wilk p:", stats.shapiro(d).pvalue)
print("Positive ranks:", wp, "Negative ranks:", wm)
print("W:", w.statistic, "p:", w.pvalue, "Improved:", (d > 0).sum())
results.append(["Periods", "Wilcoxon signed-rank", w.statistic, w.pvalue])
ranks.to_csv(OUT / "wilcoxon_ranks.csv")
U.to_csv(OUT / "period_means.csv")

# Descriptive sensitivity analysis, excluding 2020.
sens = upper[upper.year != 2020].groupby(["state", "period"]).completion.mean().unstack()
sens["difference"] = sens["2021-2025"] - sens["2016-2020"]
print("Excluding 2020: mean change:", sens.difference.mean(), "Improved:", (sens.difference > 0).sum())
sens.to_csv(OUT / "sensitivity_exclude_2020.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].hist(d, bins=7, edgecolor="white")
ax[0].set(xlabel="Later minus earlier (pp)", ylabel="Jurisdiction count", title="Period differences")
stats.probplot(d, dist="norm", plot=ax[1])
ax[1].set_title("Normal Q-Q plot")
fig.tight_layout()
fig.savefig(OUT / "period_diagnostics.png", dpi=200)
plt.close(fig)

# 4.3 Repeated-measures ANOVA (RQ2)
print("\n4.3 Repeated-measures ANOVA")
for a, b in combinations(stages, 2):
    print("Shapiro-Wilk", a, "-", b, stats.shapiro(A[a]-A[b]).pvalue)
X = A.to_numpy()
n, k = X.shape
stage_avg = X.mean(axis=0)
state_avg = X.mean(axis=1)
grand = X.mean()
SS_stage = n * np.sum((stage_avg-grand)**2)
SS_total = np.sum((X-grand)**2)
SS_state = k * np.sum((state_avg-grand)**2)
SS_error = SS_total-SS_stage-SS_state
df_stage = k-1
df_error = (n-1)*(k-1)
MS_stage = SS_stage/df_stage
MS_error = SS_error/df_error
F = MS_stage/MS_error
p_uncorrected = stats.f.sf(F, df_stage, df_error)
long = A.reset_index().melt(id_vars="state", var_name="stage", value_name="completion")
anova = AnovaRM(long, "completion", "state", within=["stage"]).fit()
assert np.isclose(F, anova.anova_table.loc["stage", "F Value"])
# Greenhouse-Geisser correction
H = np.eye(k) - np.ones((k,k))/k
C = H @ A.cov().to_numpy() @ H
eps = np.clip(np.trace(C)**2 / ((k-1)*np.trace(C @ C)), 1/(k-1), 1)
p_GG = stats.f.sf(F, df_stage*eps, df_error*eps)
eta = SS_stage/(SS_stage+SS_error)
print("Stage means:", stage_avg, "Grand mean:", grand)
calc = dict(SS_stage=SS_stage, SS_total=SS_total, SS_state=SS_state,
            SS_error=SS_error, df_stage=df_stage, df_error=df_error,
            MS_stage=MS_stage, MS_error=MS_error, F=F,
            p_uncorrected=p_uncorrected, GG_epsilon=eps, p_GG=p_GG,
            partial_eta_squared=eta)
print(pd.Series(calc))
print("Corrected df:", df_stage*eps, df_error*eps)
pd.DataFrame([calc]).to_csv(OUT / "anova_calculations.csv", index=False)
A.to_csv(OUT / "state_stage_means.csv")
results.append(["Stages", "RM ANOVA (GG)", F, p_GG])

# 4.4 Spearman rank correlations (RQ5)
print("\n4.4 Spearman correlation")
for i, j in combinations(range(k), 2):
    a, b = stages[i], stages[j]
    rho, p = stats.spearmanr(A[a], A[b])
    sum_d2 = ((A[a].rank()-A[b].rank())**2).sum()
    print(labels[i], "vs", labels[j], "rho:", rho, "p:", p, "sum(d^2):", sum_d2)
    results.append([f"{labels[i]} vs {labels[j]}", "Spearman", rho, p])
A.corr(method="spearman").to_csv(OUT / "spearman_matrix.csv")

# 4.5 Holm correction across six comparisons
summary = pd.DataFrame(results, columns=["Comparison", "Method", "Statistic", "p_before_Holm"])
reject, adjusted, _, _ = multipletests(summary.p_before_Holm, alpha=.05, method="holm")
summary["Holm_p"] = adjusted
summary["Decision"] = np.where(reject, "Reject H0", "Fail to reject H0")
print("\n4.5 Summary")
print(summary.to_string(index=False))
summary.to_csv(OUT / "hypothesis_results.csv", index=False)
print("Outputs saved to:", OUT)
