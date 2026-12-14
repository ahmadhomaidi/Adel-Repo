"""R2 / Reviewer A7 — follow-up study on technical complaints labelled 'neutral' (SEPARATE from the frozen protocol).
The keyword signal (adel_r2.TECH and PROB) was written AFTER the error analysis of revision 1 had shown that technical
complaints are the main teacher error; results are therefore optimistic and are reported only as a follow-up.
(1) Targeted-audit slice: teacher label = neutral AND technical keyword AND problem cue. We report how much of the
    teacher's negative->neutral error this slice captures and how many reviews an annotator would have to read.
(2) Label refinement with the signal (transductive, 5 seeds, Hybrid proxy): ADEL-Sent v2 vs v2 + tech signal.
Gold labels are used only for scoring. usage: python r2/r2_techcomplaint.py
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from common import make_student
from adel_r2 import ADELSentR2, tech_flags, TECH
from sklearn.metrics import f1_score, accuracy_score
import re
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'r2')
g = D.gold; t = D.Q.argmax(1); conf = D.Q.max(1); f = tech_flags(D.texts)
kw = np.array([bool(re.search(TECH, x.lower())) for x in D.texts])
err = (t == 1) & (g == 2)                                   # teacher neutral, gold negative
res = {'teacher_neu_to_neg_errors': int(err.sum()), 'teacher_neutral_total': int((t == 1).sum())}
for name, s in [('neutral & keyword', (t == 1) & kw), ('neutral & keyword & problem cue', (t == 1) & f)]:
    res[name] = dict(size=int(s.sum()), gold_neg=int((s & (g == 2)).sum()), gold_neu=int((s & (g == 1)).sum()), gold_pos=int((s & (g == 0)).sum()),
                     precision_neg=float((g[s] == 2).mean()), recall_of_errors=float((s & err).sum() / err.sum()))
res['random teacher-neutral audit: expected precision'] = float((g[t == 1] == 2).mean())
res['all reviews flagged (any teacher label)'] = int(f.sum())
make = make_student('hybrid'); rows = []
for seed in range(5):
    for name, tf in [('ADEL-Sent v2', None), ('v2 + tech signal', f)]:
        m = ADELSentR2(make, rounds=3, seed=seed, aug_pool=D.POOL, version=2, tech_flag=tf).fit(D.texts, D.Q, D.stars)
        yl = m.Y_final.argmax(1); ch = yl != t
        rows.append(dict(method=name, seed=seed, acc=accuracy_score(g, yl), f1=f1_score(g, yl, average='macro'),
                         neg_recall=float(((yl == 2) & (g == 2)).sum() / (g == 2).sum()),
                         neu_precision=float(((yl == 1) & (g == 1)).sum() / max((yl == 1).sum(), 1)),
                         changed=int(ch.sum()), fixed=int((ch & (yl == g)).sum()), broken=int((ch & (t == g)).sum()),
                         err_fixed=int((err & (yl == 2)).sum())))
R = pd.DataFrame(rows); S = R.groupby('method')[['acc', 'f1', 'neg_recall', 'neu_precision', 'changed', 'fixed', 'broken', 'err_fixed']].agg(['mean', 'std'])
res['refinement'] = {m: {k: float(v) for k, v in R[R.method == m].drop(columns=['method', 'seed']).mean().items()} for m in R.method.unique()}
R.to_csv(f'{OUT}/tech_refine_seeds.csv', index=False); json.dump(res, open(f'{OUT}/tech_followup.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'refinement'}, indent=1)); print(S.round(3).T)
