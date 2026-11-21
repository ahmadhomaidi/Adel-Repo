"""Transductive label refinement on all 443 reviews (gold-free: uses texts, teacher outputs and stars only),
evaluated post hoc against gold. 5 seeds, Hybrid proxy student; plus prior variants and the
DivideMix-lite refined targets for comparison of label quality."""
import json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import data as D
from common import make_student
from adel_core import ADELSent, CLASSES
from baselines import DivideMixLite, class_balanced
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score, confusion_matrix
make = make_student('hybrid'); g = D.gold; t = D.Q.argmax(1)
rows, labs, hist, conf = [], {}, [], {}
def rec(name, seed, yl, extra={}):
    ch = yl != t
    rows.append(dict(method=name, seed=seed, acc=accuracy_score(g, yl), f1=f1_score(g, yl, average='macro'), kappa=cohen_kappa_score(g, yl),
                     changed=int(ch.sum()), fixed=int(((yl == g) & ch).sum()), broken=int(((t == g) & ch).sum()),
                     neg_recall=float(((yl == 2) & (g == 2)).sum() / (g == 2).sum()), **extra))
    labs[f'{name}_s{seed}'] = yl.tolist()
for seed in range(5):
    for name, kw in [('ADEL-Sent v1', dict(version=1)), ('ADEL-Sent v2', dict(version=2)),
                     ('v2 prior=empirical', dict(version=2, prior='empirical')), ('v2 no rating', dict(version=2, use_star=False))]:
        m = ADELSent(make, rounds=3, seed=seed, aug_pool=D.POOL, **kw).fit(D.texts, D.Q, D.stars)
        yl = m.Y_final.argmax(1); ever = np.zeros(D.N, bool)
        rec(name, seed, yl, dict(n_suspect_final=int(m.suspect.sum()), suspect_precision=float((t[m.suspect] != g[m.suspect]).mean()) if m.suspect.any() else np.nan))
        for h in m.history: hist.append(dict(method=name, seed=seed, **h))
        conf[f'{name}_s{seed}'] = confusion_matrix(g, yl, labels=[0, 1, 2]).tolist()
    print(seed, flush=True)
R = pd.DataFrame(rows); R.to_csv('res/refine_full.csv', index=False)
pd.DataFrame(hist).to_csv('res/refine_full_history.csv', index=False)
json.dump(dict(labels=labs, confusion=conf), open('res/refine_full_labels.json', 'w'))
print(R.groupby('method')[['acc', 'f1', 'kappa', 'changed', 'fixed', 'broken', 'neg_recall', 'suspect_precision']].agg(['mean', 'std']).round(3).T)
