"""Statistics for repeated k-fold CV (R1, Reviewer A#5 / B#3).
Unit of analysis = one outer fold of one repetition (J = reps x 5 paired observations per comparison,
all sharing the same training/test split for the two methods compared).
* corrected resampled t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004): variance inflated by
  (1/J + n_test/n_train) to account for overlapping training sets across folds/repetitions.
* effect size: Cohen's d_z = mean(diff)/sd(diff); probability of superiority (wins + ties/2)/J.
* seed-level variation: SD of the repetition means.
* Holm-Bonferroni correction across the comparisons reported in one table.
"""
import numpy as np, pandas as pd
from scipy import stats

RATIO = 0.25          # n_test / n_train for 5-fold CV

def corrected_ci(x, ratio=RATIO, alpha=.05):
    x = np.asarray(x, float); J = len(x); m = x.mean(); v = x.var(ddof=1)
    se = np.sqrt((1 / J + ratio) * v); t = stats.t.ppf(1 - alpha / 2, J - 1)
    return m, m - t * se, m + t * se

def corrected_ttest(diff, ratio=RATIO):
    d = np.asarray(diff, float); J = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0: return m, (m, m), 1.0 if m == 0 else 0.0
    se = np.sqrt((1 / J + ratio) * v); t = m / se; p = 2 * stats.t.sf(abs(t), J - 1)
    tc = stats.t.ppf(.975, J - 1)
    return m, (m - tc * se, m + tc * se), p

def compare(df, a, b, metric='f1', keys=('rep', 'fold')):
    """Paired comparison of model a vs model b on identical outer folds."""
    A = df[df.model == a].set_index(list(keys))[metric]; B = df[df.model == b].set_index(list(keys))[metric]
    j = A.index.intersection(B.index); d = (A[j] - B[j]).values
    m, ci, p = corrected_ttest(d)
    sd = d.std(ddof=1)
    return dict(a=a, b=b, J=len(d), mean_a=A[j].mean(), mean_b=B[j].mean(), diff=m, ci_lo=ci[0], ci_hi=ci[1], p=p,
                dz=(m / sd if sd > 0 else 0.0), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                ps=((d > 0).sum() + .5 * (d == 0).sum()) / len(d),
                wilcoxon_p_naive=(stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0))

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def summarize(df, metric='f1', by=('model',)):
    rows = []
    for k, g in df.groupby(list(by)):
        x = g.sort_values(['rep', 'fold'])[metric].values
        m, lo, hi = corrected_ci(x)
        seed_means = g.groupby('rep')[metric].mean()
        rows.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), mean=m, ci_lo=lo, ci_hi=hi,
                         sd_fold=x.std(ddof=1), sd_seed=seed_means.std(ddof=1) if len(seed_means) > 1 else np.nan, J=len(x)))
    return pd.DataFrame(rows)

def mixed_model(df, ref='Silver-hard', metric='f1'):
    """f1 ~ model + cond + (1 | rep:fold) ; returns fixed effects of every model vs `ref` with 95% CI."""
    import statsmodels.formula.api as smf
    d = df.copy(); d['grp'] = d.rep.astype(str) + '_' + d.fold.astype(str)
    d['model'] = pd.Categorical(d.model, categories=[ref] + sorted(set(d.model) - {ref}))
    m = smf.mixedlm(f'{metric} ~ C(model) + C(cond)', d, groups=d['grp']).fit(reml=True)
    ci = m.conf_int(); out = []
    for name in m.params.index:
        if name.startswith('C(model)'):
            out.append(dict(term=name.split('T.')[1].rstrip(']'), coef=m.params[name], ci_lo=ci.loc[name, 0], ci_hi=ci.loc[name, 1], p=m.pvalues[name]))
    return pd.DataFrame(out)
