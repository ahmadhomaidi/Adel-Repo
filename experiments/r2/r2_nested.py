"""R2 nested follow-up experiments (same outer 5x5 splits, seeds and noise as exp_main.py / exp_ablate.py).
Configurations (all gold-free inside the training fold; gold used only to score the outer test fold and, post hoc,
the refined training labels):
  'v2'                         ADEL-Sent v2 as published (reproduces Table VIII exactly)
  'v2 + mitig. starmatch'      revert a change unless the new class equals the rating-implied class
  'v2 + mitig. double'         revert a change unless >= 2 evidence sources were present
  'v2 + mitig. margin0.2'      revert a change unless the final OOF margin p(new)-p(teacher) >= 0.2
  'v2 - correction - reweight' suspects detected but neither corrected nor down-weighted (Stage-3 reconciliation)
  'v2 + tech signal'           follow-up study (Reviewer A7): technical-complaint keyword signal, see adel_r2.py
usage: python r2/r2_nested.py <student> <reps> <conds> <configs comma-separated or all>
"""
import os, sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from common import make_student, outer_splits, add_noise, metrics
from adel_r2 import ADELSentR2, tech_flags
from sklearn.metrics import precision_recall_fscore_support
ST = sys.argv[1]; REPS = [int(x) for x in sys.argv[2].split(',')]; CONDS = sys.argv[3].split(',')
CFG = {'v2': {}, 'v2 + mitig. starmatch': dict(mitigate='starmatch'), 'v2 + mitig. double': dict(mitigate='double'),
       'v2 + mitig. margin0.2': dict(mitigate='margin:0.2'),
       'v2 - correction - reweight': dict(use_correction=False, use_reweight=False), 'v2 + tech signal': dict(tech=True)}
SEL = list(CFG) if len(sys.argv) < 5 or sys.argv[4] == 'all' else sys.argv[4].split(',')
make = make_student(ST); POOL = D.POOL if ST != 'tfidf' else None; TECH = tech_flags(D.texts)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'r2')
out_f = f'{OUT}/nested_{ST}_{"-".join(CONDS)}_{len(SEL)}cfg_r{"".join(map(str, REPS))}.csv'
rows = []
for rep in REPS:
    for k, (tr, te) in enumerate(outer_splits(rep)):
        t0 = time.time(); trt = [D.texts[i] for i in tr]; tet = [D.texts[i] for i in te]
        for cond in CONDS:
            Qtr = add_noise(D.Q[tr], cond, np.random.default_rng(1000 * rep + k)); t_tr = Qtr.argmax(1); g_tr = D.gold[tr]
            for name in SEL:
                cfg = dict(CFG[name]); tf = TECH[tr] if cfg.pop('tech', False) else None
                m = ADELSentR2(make, rounds=3, seed=10 * rep + k, aug_pool=POOL, version=2, tech_flag=tf, **cfg).fit(trt, Qtr, D.stars[tr])
                p = m.predict_proba(tet).argmax(1); y = D.gold[te]
                pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
                yl = m.Y_final.argmax(1); ch = yl != t_tr
                rows.append(dict(student=ST, config=name, cond=cond, rep=rep, fold=k, **metrics(y, p),
                                 f1_neu=f[1], f1_neg=f[2], rec_neg=rc[2], prec_neg=pr[2], rec_neu=rc[1],
                                 label_acc=float((yl == g_tr).mean()), changed=int(ch.sum()), fixed=int((ch & (yl == g_tr)).sum()),
                                 broken=int((ch & (t_tr == g_tr)).sum()), reverted=int(m.reverted.sum())))
        pd.DataFrame(rows).to_csv(out_f, index=False)
        print(f'{ST} rep{rep} fold{k} {time.time() - t0:.0f}s', flush=True)
R = pd.DataFrame(rows)
print(R.groupby(['cond', 'config'])[['f1', 'f1_neg', 'rec_neg', 'label_acc', 'changed', 'fixed', 'broken']].mean().round(3))
