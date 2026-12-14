"""R2 / Reviewer B3 — sensitivity of the main conclusions to the single-adjudicator gold labels.
Re-scores the stored outer-test predictions (no retraining) against three alternative references:
  'agreed only'  : only reviews on which both annotators agreed (adjudicated reviews removed from every test fold)
  'annotator 1'  : gold := annotator-1 label for every review
  'annotator 2'  : gold := annotator-2 label for every review
and re-computes teacher label quality and the refined-label quality of Table VII on the same references.
Training was not changed (models trained on silver labels never saw gold; Gold-trained used adjudicated labels).
usage: python r2/r2_adjudication_sensitivity.py
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import f1_score, accuracy_score
from stats_utils import corrected_ci, corrected_ttest
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, '..', '..', 'results')
d = pd.read_csv(os.path.join(H, '..', '..', 'data', 'adel_sent_dataset_gold.csv')); M = {'positive': 0, 'neutral': 1, 'negative': 2}
g, a1, a2 = d.label_gold.map(M).values, d.gold_a1.map(M).values, d.gold_a2.map(M).values; agree = a1 == a2; t = d[['p_pos', 'p_neu', 'p_neg']].values.argmax(1)
REFS = {'adjudicated gold': (g, np.ones(len(g), bool)), 'agreed only': (g, agree), 'annotator 1': (a1, np.ones(len(g), bool)), 'annotator 2': (a2, np.ones(len(g), bool))}
out = {'n_agreed': int(agree.sum()), 'teacher': {}, 'refined_v2': {}, 'students': []}
L = json.load(open(f'{RES}/refine_full_labels.json'))['labels']
for name, (y, msk) in REFS.items():
    out['teacher'][name] = dict(acc=accuracy_score(y[msk], t[msk]), f1=f1_score(y[msk], t[msk], average='macro'))
    v2 = [np.array(L[f'ADEL-Sent v2_s{s}']) for s in range(5)]
    out['refined_v2'][name] = dict(acc=float(np.mean([accuracy_score(y[msk], v[msk]) for v in v2])), f1=float(np.mean([f1_score(y[msk], v[msk], average='macro') for v in v2])))
rows = []
for s in ['emb', 'hybrid']:
    for p in json.load(open(f'{RES}/main_{s}_r01234_preds.json')):
        if p['cond'] not in ('none', 'U20'): continue
        idx = np.array(p['idx']); pr = np.array(p['pred'])
        for name, (y, msk) in REFS.items():
            k = msk[idx]; rows.append(dict(student=s, cond=p['cond'], model=p['model'], rep=p['rep'], fold=p['fold'], ref=name,
                                           f1=f1_score(y[idx][k], pr[k], average='macro', labels=[0, 1, 2])))
R = pd.DataFrame(rows); summ = []
for (s, c, ref), G in R.groupby(['student', 'cond', 'ref']):
    A = G[G.model == 'ADEL-Sent v2'].set_index(['rep', 'fold']).f1
    for b in ['Silver-hard', 'CL', 'Co-teaching', 'DivideMix-lite', 'Gold-trained (upper bound)']:
        B = G[G.model == b].set_index(['rep', 'fold']).f1
        if not len(B): continue
        m, (lo, hi), pv = corrected_ttest((A - B.loc[A.index]).values)
        summ.append(dict(student=s, cond=c, ref=ref, vs=b, v2=A.mean(), other=B.mean(), diff=m, lo=lo, hi=hi, p=pv))
S = pd.DataFrame(summ); S.to_csv(f'{RES}/r2/adjudication_sensitivity.csv', index=False)
json.dump(out, open(f'{RES}/r2/adjudication_sensitivity.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'students'}, indent=1, default=float))
pd.set_option('display.width', 200); print(S[S.student == 'hybrid'].round(3).to_string())
