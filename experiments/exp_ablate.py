"""Ablation, v2-component isolation, rating-prior sensitivity and hyper-parameter sensitivity (R1).
Same nested protocol as exp_main.py. For every configuration two scores are logged on the outer-test fold:
  f1       : macro-F1 against human gold labels (post-hoc evaluation only)
  f1_dev   : macro-F1 against the *clean teacher* labels (gold-free development criterion; meaningful under
             synthetic noise, where it measures recovery of the un-corrupted silver labels)
usage: python exp_ablate.py <student> <reps> <conds> <group: ablation|prior|sens|all>
"""
import sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import data as D
from common import make_student, outer_splits, add_noise, metrics
from adel_core import ADELSent
from sklearn.metrics import f1_score

ST = sys.argv[1]; REPS = [int(x) for x in sys.argv[2].split(',')]
CONDS = sys.argv[3].split(','); GROUP = sys.argv[4]; GROUPS = GROUP.split('+')
make = make_student(ST); POOL = D.POOL if ST != 'tfidf' else None

V2 = dict(version=2)
CFG = {}
if GROUP == 'all' or 'ablation' in GROUPS:
    CFG.update({
        'v2 (full)': V2,
        'v2 - reweighting': dict(V2, use_reweight=False),
        'v2 - label correction': dict(V2, use_correction=False),
        'v2 - augmentation': dict(V2, use_aug=False),
        'v2 - rating information': dict(V2, use_star=False),
        'v2 - class balance': dict(V2, use_classbal=False),
        'v2 - confidence trigger': dict(V2, use_conf=False),
        'v2 - small-loss gate': dict(V2, gate=False),
        'v2 - weight constraint': dict(V2, cap=False),
        'v2 - v2 aug. rule': dict(V2, aug_rule=1),
        'v1': dict(version=1),
        'v1 + small-loss gate': dict(version=1, gate=True),
        'v1 + weight constraint': dict(version=1, cap=True),
        'v1 + v2 aug. rule': dict(version=1, aug_rule=2),
    })
if GROUP == 'all' or 'prior' in GROUPS:
    CFG.update({f'prior={p}': dict(V2, prior=p) for p in ['default', 'weak', 'strong', 'uniform', 'empirical']})
    CFG['prior=none (no rating)'] = dict(V2, use_star=False)
if GROUP == 'all' or 'sens' in GROUPS:
    for k, vals in dict(tau_conf=[.80, .95], eta=[.3, .9], q_gate=[.05, .30], rounds=[1, 5], lam=[.2, .8],
                        w_clip=[1.5, 3.0], inner_folds=[3, 5], n_aug=[1, 4]).items():
        for v in vals: CFG[f'{k}={v}'] = dict(V2, **{k: v})
    CFG['default (v2)'] = V2

rows = []; out_f = f'res/ablate_{ST}_{GROUP}_r{"".join(map(str, REPS))}.csv'
for rep in REPS:
    for k, (tr, te) in enumerate(outer_splits(rep)):
        t0 = time.time(); trt = [D.texts[i] for i in tr]; tet = [D.texts[i] for i in te]
        for cond in CONDS:
            Qtr = add_noise(D.Q[tr], cond, np.random.default_rng(1000 * rep + k))
            for name, cfg in CFG.items():
                cfg = dict(cfg); r = cfg.pop('rounds', 3)
                m = ADELSent(make, rounds=r, seed=10 * rep + k, aug_pool=POOL, **cfg).fit(trt, Qtr, D.stars[tr])
                p = m.predict_proba(tet).argmax(1)
                rows.append(dict(student=ST, config=name, cond=cond, rep=rep, fold=k, **metrics(D.gold[te], p),
                                 f1_dev=f1_score(D.Q[te].argmax(1), p, average='macro'),
                                 refined_label_acc=float((m.Y_final.argmax(1) == D.gold[tr]).mean()),
                                 n_suspect=int(m.suspect.sum())))
        pd.DataFrame(rows).to_csv(out_f, index=False)
        print(f'{ST} {GROUP} rep{rep} fold{k} {time.time() - t0:.0f}s', flush=True)
R = pd.DataFrame(rows)
print(R.groupby(['config', 'cond']).f1.mean().unstack().round(3))
