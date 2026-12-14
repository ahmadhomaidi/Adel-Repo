"""R2 / Reviewer A5 — class-wise Precision, Recall, F1 (+ corrected 95% CI) of every student on the outer TEST folds.
Uses only stored test-fold predictions (results/main_*_preds.json, results/bert_*_preds.json); gold labels are used
exclusively to score test folds. No model is retrained, so nothing can leak into training.
usage (from experiments/):  python r2/r2_perclass.py
"""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import precision_recall_fscore_support
from stats_utils import corrected_ci, corrected_ttest, holm
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', '..', 'results')
gold = pd.read_csv(os.path.join(HERE, '..', '..', 'data', 'adel_sent_dataset_gold.csv')).label_gold.map({'positive': 0, 'neutral': 1, 'negative': 2}).values
C = ['Positive', 'Neutral', 'Negative']
MODELS = ['Teacher (zero-shot)', 'Silver-hard', 'CL', 'Co-teaching', 'DivideMix-lite', 'ADEL-Sent v2', 'Gold-trained (upper bound)']
rows = []
def score(student, P):
    for p in P:
        y = gold[p['idx']]; pr, rc, f, sup = precision_recall_fscore_support(y, p['pred'], labels=[0, 1, 2], zero_division=0)
        for k in range(3):
            rows.append(dict(student=student, model=p['model'].replace('Gold-trained', 'Gold-trained (upper bound)') if p['model'] == 'Gold-trained' else p['model'],
                             cond=p['cond'], rep=p['rep'], fold=p['fold'], cls=C[k], P=pr[k], R=rc[k], F1=f[k], support=int(sup[k])))
for s in ['tfidf', 'emb', 'hybrid']:
    P = [p for p in json.load(open(f'{RES}/main_{s}_r01234_preds.json')) if p['cond'] in ('none', 'U20') and p['model'] in MODELS]
    score(s, P)
# IndoBERT-FT: test-fold predictions are stored for repetition 1 (Silver-hard, Gold-trained, ADEL-Sent v2; natural noise)
B = json.load(open(f'{RES}/bert_r1_none_Silv-Gold-ADEL_fall_preds.json'))
score('indobert-ft', B)
D = pd.DataFrame(rows); D.to_csv(f'{RES}/r2/perclass_folds.csv', index=False)
out = []
for (s, m, c, k), g in D.groupby(['student', 'model', 'cond', 'cls']):
    g = g.sort_values(['rep', 'fold']); r = dict(student=s, model=m, cond=c, cls=k, J=len(g))
    for met in ('P', 'R', 'F1'):
        mu, lo, hi = corrected_ci(g[met].values); r.update({met: mu, f'{met}_lo': lo, f'{met}_hi': hi})
    out.append(r)
S = pd.DataFrame(out); S.to_csv(f'{RES}/r2/perclass_summary.csv', index=False)
# paired comparison of ADEL-Sent v2 vs each comparator on class-wise F1 (Neutral, Negative), Holm within student x cond
cmp = []
for (s, c), g in D.groupby(['student', 'cond']):
    block = []
    for k in ('Neutral', 'Negative'):
        A = g[(g.model == 'ADEL-Sent v2') & (g.cls == k)].set_index(['rep', 'fold']).F1
        for b in ['Silver-hard', 'CL', 'Co-teaching', 'DivideMix-lite', 'Gold-trained (upper bound)']:
            Bv = g[(g.model == b) & (g.cls == k)].set_index(['rep', 'fold']).F1; j = A.index.intersection(Bv.index)
            if len(j) < 3: continue
            m, (lo, hi), p = corrected_ttest((A[j] - Bv[j]).values)
            block.append(dict(student=s, cond=c, cls=k, vs=b, J=len(j), diff=m, lo=lo, hi=hi, p=p, wins=int(((A[j] - Bv[j]) > 0).sum())))
    if block:
        for r, q in zip(block, holm([r['p'] for r in block])): r['p_holm'] = q
        cmp += block
pd.DataFrame(cmp).to_csv(f'{RES}/r2/perclass_compare.csv', index=False)
pd.set_option('display.width', 220)
v = S[S.student.isin(['hybrid', 'emb', 'indobert-ft'])].copy()
v['F1 [CI]'] = v.apply(lambda r: f"{r.F1:.3f} [{r.F1_lo:.3f},{r.F1_hi:.3f}]", axis=1)
print(v.pivot_table(index=['student', 'cond', 'model'], columns='cls', values='F1 [CI]', aggfunc='first').to_string())
print(v.pivot_table(index=['student', 'cond', 'model'], columns='cls', values=['P', 'R'], aggfunc='first').round(3).to_string())
X = pd.DataFrame(cmp); print(X[X.student.isin(['hybrid', 'emb'])].round(3).to_string())
