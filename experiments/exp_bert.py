"""IndoBERT fine-tuning experiments (R1), nested protocol identical to exp_main.py.
Models per outer fold: Silver-hard FT, Gold-trained FT (upper bound), CL (proxy OOF) + FT,
Co-teaching (two IndoBERT networks), ADEL-Sent v2 with Hybrid proxy error signal.
usage: python exp_bert.py <reps> <conds> [models]
"""
import sys, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import data as D
from common import make_student, outer_splits, add_noise, metrics
from adel_core import perturb_test
import random
from adel_core import ADELSent
from baselines import oof_probs, class_balanced, _noise_rate, K
from bert_student import BertFT, CoTeachingBert
from cleanlab.filter import find_label_issues

REPS = [int(x) for x in sys.argv[1].split(',')]; CONDS = sys.argv[2].split(',')
MODELS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['Silver-hard', 'Gold-trained', 'CL', 'Co-teaching', 'ADEL-Sent v2']
proxy = make_student('hybrid')
out_f = f'res/bert_r{"".join(map(str, REPS))}_{"_".join(CONDS)}_{"-".join(m[:4] for m in MODELS)}_f{"".join(sys.argv[4].split(",")) if len(sys.argv) > 4 else "all"}.csv'
rows, preds = [], []

def cbw(Y):
    Y = np.asarray(Y); mass = Y.sum(0) + 1e-6; cw = mass.sum() / (K * mass); return (Y * cw[None, :]).sum(1)

def log(name, cond, rep, k, te, P, sec, extra=None):
    for s, p in P.items():
        r = dict(student='indobert-ft', model=name, cond=cond, rep=rep, fold=k, split=s, sec=sec, **metrics(D.gold[te], p))
        if extra: r.update(extra)
        rows.append(r)
    preds.append(dict(model=name, cond=cond, rep=rep, fold=k, idx=te.tolist(), pred=P['clean'].tolist()))

def evaluate(m, te, k):
    # 'perturbed' reproduces the original submission's test perturbation exactly (rng = Random(7 + fold))
    rng_te = random.Random(7 + k); te_txt = [D.texts[i] for i in te]
    return {'clean': m.predict_proba(te_txt).argmax(1), 'perturbed': m.predict_proba([perturb_test(t, rng_te) for t in te_txt]).argmax(1)}

FOLDS = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [0, 1, 2, 3, 4]
for rep in REPS:
    for k, (tr, te) in enumerate(outer_splits(rep)):
        if k not in FOLDS: continue
        seed = 10 * rep + k; trt = [D.texts[i] for i in tr]
        for cond in CONDS:
            Qtr = add_noise(D.Q[tr], cond, np.random.default_rng(1000 * rep + k)); y = Qtr.argmax(1); Y = np.eye(K)[y]
            for name in MODELS:
                if name == 'Gold-trained' and cond != 'none': continue
                t0 = time.time(); ex = {}
                if name == 'Silver-hard':
                    m = BertFT(seed=seed).fit(trt, Y, np.ones(len(tr)))
                elif name == 'Gold-trained':
                    m = BertFT(seed=seed).fit(trt, np.eye(K)[D.gold[tr]], np.ones(len(tr)))
                elif name == 'CL':
                    P = oof_probs(class_balanced(proxy), trt, Y, np.ones(len(tr)), seed=seed)
                    keep = ~find_label_issues(y, P, filter_by='prune_by_noise_rate'); ex['n_removed'] = int((~keep).sum())
                    m = BertFT(seed=seed).fit([trt[i] for i in np.where(keep)[0]], Y[keep], cbw(Y[keep]))
                elif name == 'Co-teaching':
                    P = oof_probs(class_balanced(proxy), trt, Y, np.ones(len(tr)), seed=seed)
                    tau = _noise_rate(y, P); ex['tau'] = tau
                    m = CoTeachingBert(tau, seed=seed).fit(trt, Y, cbw(Y))
                elif name == 'ADEL-Sent v2':
                    m = ADELSent(proxy, rounds=3, seed=seed, aug_pool=D.POOL, version=2,
                                 make_final=lambda: BertFT(seed=seed)).fit(trt, Qtr, D.stars[tr])
                    ex.update(refined_label_acc=float((m.Y_final.argmax(1) == D.gold[tr]).mean()), n_suspect=int(m.suspect.sum()))
                log(name, cond, rep, k, te, evaluate(m, te, k), round(time.time() - t0, 1), ex)
                print(f'rep{rep} fold{k} {cond} {name} f1={rows[-2]["f1"]:.3f} {time.time() - t0:.0f}s', flush=True)
                pd.DataFrame(rows).to_csv(out_f, index=False); json.dump(preds, open(out_f.replace('.csv', '_preds.json'), 'w'))
R = pd.DataFrame(rows)
print(R[R.split == 'clean'].groupby(['cond', 'model']).f1.agg(['mean', 'std']).round(3))
