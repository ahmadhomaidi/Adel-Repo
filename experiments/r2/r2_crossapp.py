"""R2 / Reviewer A1 — cross-application generalisation protocol (ready to run on a NEW annotated app-review dataset).
No result of this script is reported in the manuscript until a second application has been annotated.

Input CSV (one row per review; see protocol_crossapp.md and the annotation template):
  review_id, text, star (1-5), gold_a1, gold_a2 [, gold_conf1, gold_conf2] [, label_gold (after adjudication)]
  optional teacher columns p_pos, p_neu, p_neg; if absent the teacher (SMSA_PATH or
  mdhugol/indonesia-bert-sentiment-classification; LABEL_0=pos, LABEL_1=neu, LABEL_2=neg) is run here.
Steps (frozen ADEL-Sent v2 hyper-parameters; nothing is tuned on the new app):
  1 inter-annotator agreement: Cohen kappa (overall + per class, one-vs-rest), observed agreement, bootstrap 95% CI
  2 teacher label quality against gold (P/R/F1 per class, macro-F1, kappa)
  3 gold-free label refinement on all reviews (ADEL-Sent v2, Hybrid proxy, 5 seeds) scored against gold
  4 nested repeated 5x5 CV of students (Silver-hard, CL, Co-teaching, DivideMix-lite, ADEL-Sent v2, Gold-trained) on
    natural teacher noise; corrected resampled t-test + 95% CI, Holm over the 4 comparisons per student; class-wise F1
usage (from experiments/):
  python r2/r2_crossapp.py --data path/new_app.csv --name appB [--reps 0,1,2,3,4] [--students emb,hybrid]
"""
import os, sys, json, argparse, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from adel_core import ADELSent, perturb, C2I
from common import make_student
from baselines import SilverHard, ConfidentLearning, CoTeachingLite, DivideMixLite, GoldOracle, class_balanced
from stats_utils import corrected_ci, corrected_ttest, holm

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--reps', default='0,1,2,3,4'); ap.add_argument('--students', default='emb,hybrid'); ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--no-star', action='store_true', help='ratings unavailable: run ADEL-Sent v2 without rating evidence (use_star=False)')
A = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'crossapp', A.name); os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(A.data); d['text'] = d.text.astype(str); texts = d.text.tolist(); N = len(d)
NOSTAR = A.no_star or 'star' not in d.columns
stars = np.full(N, 3) if NOSTAR else d.star.astype(int).values
ADEL_KW = dict(use_star=False) if NOSTAR else {}
ADEL_NAME = 'ADEL-Sent v2 (no rating)' if NOSTAR else 'ADEL-Sent v2'
a1 = d.gold_a1.str.lower().map(C2I).values; a2 = d.gold_a2.str.lower().map(C2I).values
if 'label_gold' in d and d.label_gold.notna().all(): gold = d.label_gold.str.lower().map(C2I).values
else:
    assert (a1 == a2).all(), 'adjudicated label_gold is required when annotators disagree'; gold = a1
rep = {}
# ---- 1 agreement ----
def kappa_ci(x, y, B=2000, seed=0):
    r = np.random.default_rng(seed); ks = [cohen_kappa_score(x[i], y[i]) for i in (r.integers(0, len(x), len(x)) for _ in range(B))]
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))
rep['agreement'] = dict(n=N, kappa=float(cohen_kappa_score(a1, a2)), kappa_ci95=kappa_ci(a1, a2), Po=float((a1 == a2).mean()),
                        kappa_per_class={c: float(cohen_kappa_score(a1 == k, a2 == k)) for c, k in C2I.items()},
                        n_disagree=int((a1 != a2).sum()), confusion_a1_a2=confusion_matrix(a1, a2, labels=[0, 1, 2]).tolist(),
                        gold_distribution=np.bincount(gold, minlength=3).tolist())
# ---- 2 teacher ----
if not {'p_pos', 'p_neu', 'p_neg'} <= set(d.columns):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path = os.environ.get('SMSA_PATH', 'mdhugol/indonesia-bert-sentiment-classification')
    tok = AutoTokenizer.from_pretrained(path); m = AutoModelForSequenceClassification.from_pretrained(path).eval(); P = []
    with torch.no_grad():
        for i in range(0, N, 32):
            b = tok(texts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors='pt'); P.append(torch.softmax(m(**b).logits, -1).numpy())
    P = np.vstack(P); d['p_pos'], d['p_neu'], d['p_neg'] = P[:, 0], P[:, 1], P[:, 2]; d.to_csv(f'{OUT}/data_with_teacher.csv', index=False)
Q = d[['p_pos', 'p_neu', 'p_neg']].values; t = Q.argmax(1)
def quality(y):
    pr, rc, f, _ = precision_recall_fscore_support(gold, y, labels=[0, 1, 2], zero_division=0)
    return dict(acc=float(accuracy_score(gold, y)), macro_f1=float(f1_score(gold, y, average='macro')), kappa=float(cohen_kappa_score(gold, y)),
                P=pr.tolist(), R=rc.tolist(), F1=f.tolist())
rep['teacher'] = quality(t)
# ---- 3 gold-free refinement ----
POOL = {x: [perturb(x, random.Random(42 + i)) for _ in range(4)] for i, x in enumerate(texts)}
make_h = make_student('hybrid'); ref = []
for s in range(A.seeds):
    m = ADELSent(make_h, rounds=3, seed=s, aug_pool=POOL, version=2, **ADEL_KW).fit(texts, Q, stars); yl = m.Y_final.argmax(1); ch = yl != t
    ref.append(dict(seed=s, **{k: v for k, v in quality(yl).items() if k in ('acc', 'macro_f1', 'kappa')}, changed=int(ch.sum()),
                    fixed=int((ch & (yl == gold)).sum()), broken=int((ch & (t == gold)).sum()), wrong2wrong=int((ch & (t != gold) & (yl != gold)).sum())))
rep['adel_variant'] = ADEL_NAME; rep['refinement_v2'] = pd.DataFrame(ref).drop(columns='seed').mean().to_dict()
# ---- 4 nested students ----
rows = []
for st in A.students.split(','):
    make = make_student(st); pool = POOL if st != 'tfidf' else None
    for r in [int(x) for x in A.reps.split(',')]:
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=100 + r).split(np.zeros(N), gold)):
            seed = 10 * r + k; cb = class_balanced(make); trt = [texts[i] for i in tr]; tet = [texts[i] for i in te]
            B = {'Silver-hard': SilverHard(make), 'CL': ConfidentLearning(cb, seed=seed), 'Co-teaching': CoTeachingLite(cb, seed=seed),
                 'DivideMix-lite': DivideMixLite(cb, seed=seed), ADEL_NAME: ADELSent(make, rounds=3, seed=seed, aug_pool=pool, version=2, **ADEL_KW)}
            for name, mdl in B.items():
                p = mdl.fit(trt, Q[tr], stars[tr]).predict_proba(tet).argmax(1); f = precision_recall_fscore_support(gold[te], p, labels=[0, 1, 2], zero_division=0)[2]
                rows.append(dict(student=st, model=name, rep=r, fold=k, f1=f1_score(gold[te], p, average='macro'), f1_pos=f[0], f1_neu=f[1], f1_neg=f[2]))
            p = GoldOracle(make).fit(trt, gold[tr]).predict_proba(tet).argmax(1); f = precision_recall_fscore_support(gold[te], p, labels=[0, 1, 2], zero_division=0)[2]
            rows.append(dict(student=st, model='Gold-trained', rep=r, fold=k, f1=f1_score(gold[te], p, average='macro'), f1_pos=f[0], f1_neu=f[1], f1_neg=f[2]))
            print(st, r, k, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/nested_folds.csv', index=False); summ, cmp = [], []
for (st, mo), g in R.groupby(['student', 'model']):
    row = dict(student=st, model=mo, J=len(g))
    for met in ('f1', 'f1_pos', 'f1_neu', 'f1_neg'):
        mu, lo, hi = corrected_ci(g.sort_values(['rep', 'fold'])[met].values); row.update({met: mu, f'{met}_lo': lo, f'{met}_hi': hi})
    summ.append(row)
for st, g in R.groupby('student'):
    A2 = g[g.model == ADEL_NAME].set_index(['rep', 'fold']).f1; blk = []
    for b in ['Silver-hard', 'CL', 'Co-teaching', 'DivideMix-lite']:
        Bv = g[g.model == b].set_index(['rep', 'fold']).f1; dd = (A2 - Bv.loc[A2.index]).values; m_, (lo, hi), p = corrected_ttest(dd)
        blk.append(dict(student=st, vs=b, diff=m_, lo=lo, hi=hi, p=p, wins=int((dd > 0).sum()), J=len(dd)))
    for x, q in zip(blk, holm([x['p'] for x in blk])): x['p_holm'] = q
    cmp += blk
pd.DataFrame(summ).to_csv(f'{OUT}/nested_summary.csv', index=False); pd.DataFrame(cmp).to_csv(f'{OUT}/nested_compare.csv', index=False)
json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1, default=float)
print(json.dumps(rep, indent=1, default=float)); print(pd.DataFrame(summ).round(3).to_string()); print(pd.DataFrame(cmp).round(3).to_string())
