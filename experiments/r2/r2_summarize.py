"""Summarise R2 nested runs: mean + corrected 95% CI per config, paired difference vs 'v2' (corrected t-test)."""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stats_utils import corrected_ci, corrected_ttest
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'r2')
R = pd.concat([pd.read_csv(f) for f in glob.glob(f'{OUT}/nested_*cfg_r01234.csv')])
rows = []
for (s, c, k), g in R.groupby(['student', 'cond', 'config']):
    g = g.sort_values(['rep', 'fold']); mu, lo, hi = corrected_ci(g.f1.values)
    base = R[(R.student == s) & (R.cond == c) & (R.config == 'v2')].set_index(['rep', 'fold'])
    gg = g.set_index(['rep', 'fold']); j = gg.index.intersection(base.index)
    d = (gg.f1[j] - base.f1[j]).values; dm, (dlo, dhi), p = corrected_ttest(d) if k != 'v2' else (0, (0, 0), 1)
    dn = (gg.f1_neg[j] - base.f1_neg[j]).values; dnm, (dnlo, dnhi), pn = corrected_ttest(dn) if k != 'v2' else (0, (0, 0), 1)
    rows.append(dict(student=s, cond=c, config=k, J=len(g), f1=mu, lo=lo, hi=hi, d_vs_v2=dm, d_lo=dlo, d_hi=dhi, p=p, wins=int((d > 0).sum()),
                     f1_neg=g.f1_neg.mean(), d_neg=dnm, d_neg_lo=dnlo, d_neg_hi=dnhi, rec_neg=g.rec_neg.mean(), label_acc=g.label_acc.mean(),
                     changed=g.changed.mean(), fixed=g.fixed.mean(), broken=g.broken.mean()))
S = pd.DataFrame(rows); S.to_csv(f'{OUT}/nested_summary.csv', index=False)
pd.set_option('display.width', 250); print(S.round(3).to_string())
