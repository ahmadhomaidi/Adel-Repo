"""Main nested experiment (R1).
Outer loop: 5 repetitions x stratified 5-fold CV on the 443 gold-annotated reviews (25 outer folds).
Inner loop: every label-refinement method (ADEL-Sent, CL, Co-teaching, DivideMix-lite) is fit ONLY on the
outer-training fold using teacher outputs (+ star ratings for ADEL-Sent); gold labels of the outer-training fold
are used only by the GoldOracle upper bound. Outer-test gold labels are touched only in metrics().
usage: python exp_main.py <student> <reps e.g. 0,1,2,3,4> <conds e.g. none,U20> <methods|all>
"""
import sys, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import data as D
from common import make_student, outer_splits, add_noise, metrics, evaluate
from adel_core import ADELSent
from baselines import SilverHard, ConfidentLearning, CoTeachingLite, DivideMixLite, GoldOracle, class_balanced

ST = sys.argv[1]; REPS = [int(x) for x in sys.argv[2].split(',')]
CONDS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['none', 'U10', 'U20', 'U30', 'N2U40', 'U2N40', 'FD20']
METH = sys.argv[4].split(',') if len(sys.argv) > 4 and sys.argv[4] != 'all' else \
    ['Silver-hard', 'Silver-hard + CB', 'CL', 'Co-teaching', 'DivideMix-lite', 'ADEL-Sent v1', 'ADEL-Sent v2']
TAG = sys.argv[5] if len(sys.argv) > 5 else ''
make = make_student(ST)
POOL = D.POOL if ST != 'tfidf' else None
out_f = f'res/main_{ST}{TAG}_r{"".join(map(str, REPS))}.csv'
rows, preds = [], []

def builders(seed):
    cb = class_balanced(make)          # baselines get the same class-balance weighting as ADEL-Sent
    return {'Silver-hard': lambda: SilverHard(make),
            'Silver-hard + CB': lambda: SilverHard(cb),
            'CL': lambda: ConfidentLearning(cb, seed=seed),
            'Co-teaching': lambda: CoTeachingLite(cb, seed=seed),
            'DivideMix-lite': lambda: DivideMixLite(cb, seed=seed),
            'ADEL-Sent v1': lambda: ADELSent(make, rounds=3, seed=seed, aug_pool=POOL, version=1),
            'ADEL-Sent v2': lambda: ADELSent(make, rounds=3, seed=seed, aug_pool=POOL, version=2)}

def log(model, cond, rep, k, te, P, extra=None):
    for s, p in P.items():
        r = dict(student=ST, model=model, cond=cond, rep=rep, fold=k, split=s, **metrics(D.gold[te], p))
        if extra: r.update(extra)
        rows.append(r)
    if P.get('clean') is not None:
        preds.append(dict(student=ST, model=model, cond=cond, rep=rep, fold=k, idx=te.tolist(), pred=P['clean'].tolist()))

for rep in REPS:
    for k, (tr, te) in enumerate(outer_splits(rep)):
        t0 = time.time(); seed = 10 * rep + k
        trt = [D.texts[i] for i in tr]
        if 'none' in CONDS and TAG == '':
            # reference rows (computed once per fold)
            log('Teacher (zero-shot)', 'none', rep, k, te, {'clean': D.Q[te].argmax(1)})
            star = np.array([0 if s >= 4 else (1 if s == 3 else 2) for s in D.stars[te]])
            log('Star heuristic', 'none', rep, k, te, {'clean': star})
            g = GoldOracle(make).fit(trt, D.gold[tr]); log('Gold-trained (upper bound)', 'none', rep, k, te, evaluate(g, te))
        for cond in CONDS:
            rng = np.random.default_rng(1000 * rep + k)
            Qtr = add_noise(D.Q[tr], cond, rng)
            noise_true = float((Qtr.argmax(1) != D.gold[tr]).mean())     # for reporting only
            B = builders(seed)
            for name in METH:
                m = B[name]().fit(trt, Qtr, D.stars[tr])
                ex = {'train_label_err': noise_true}
                if hasattr(m, 'Y_final'):
                    yf = m.Y_final.argmax(1)
                    ex.update(refined_label_acc=float((yf == D.gold[tr]).mean()),
                              n_suspect=int(m.suspect.sum()))
                log(name, cond, rep, k, te, evaluate(m, te), ex)
        pd.DataFrame(rows).to_csv(out_f, index=False)
        json.dump(preds, open(out_f.replace('.csv', '_preds.json'), 'w'))
        print(f'{ST} rep{rep} fold{k} {time.time() - t0:.0f}s', flush=True)

R = pd.DataFrame(rows)
print(R[R.split == 'clean'].groupby(['cond', 'model']).f1.mean().unstack(0).round(3))
