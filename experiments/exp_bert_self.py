"""Proxy-validity experiment (Reviewer B): ADEL-Sent v2 where IndoBERT-FT generates its OWN out-of-fold errors
(make_student = BertFT) versus the Hybrid proxy, on identical outer folds and identical inner splits.
Logs: agreement between proxy and IndoBERT OOF predictions per round (accuracy-agreement, Cohen's kappa),
Jaccard overlap of suspect sets, refined-label accuracy vs gold, and final test macro-F1.
usage: python exp_bert_self.py <rep> <folds> <cond>
"""
import sys, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import data as D
from common import make_student, outer_splits, add_noise, metrics, evaluate
from adel_core import ADELSent
from bert_student import BertFT
from sklearn.metrics import cohen_kappa_score

rep = int(sys.argv[1]); FOLDS = [int(x) for x in sys.argv[2].split(',')]; cond = sys.argv[3] if len(sys.argv) > 3 else 'none'
proxy = make_student('hybrid'); rows = []
out_f = f'res/bertself_r{rep}_f{"".join(map(str, FOLDS))}_{cond}.csv'
for k, (tr, te) in enumerate(outer_splits(rep)):
    if k not in FOLDS: continue
    seed = 10 * rep + k; trt = [D.texts[i] for i in tr]
    Qtr = add_noise(D.Q[tr], cond, np.random.default_rng(1000 * rep + k))
    t0 = time.time()
    mp = ADELSent(proxy, rounds=3, seed=seed, aug_pool=D.POOL, version=2, make_final=lambda: BertFT(seed=seed)).fit(trt, Qtr, D.stars[tr])
    tp = time.time() - t0; t0 = time.time()
    ms = ADELSent(lambda: BertFT(seed=seed), rounds=3, seed=seed, aug_pool=D.POOL, version=2).fit(trt, Qtr, D.stars[tr])
    ts = time.time() - t0
    r = dict(rep=rep, fold=k, cond=cond, sec_proxy=tp, sec_self=ts)
    for i, (Pp, Ps) in enumerate(zip(mp.oof, ms.oof)):
        a, b = Pp.argmax(1), Ps.argmax(1)
        r[f'oof_agree_r{i + 1}'] = float((a == b).mean()); r[f'oof_kappa_r{i + 1}'] = float(cohen_kappa_score(a, b))
        r[f'oof_acc_gold_proxy_r{i + 1}'] = float((a == D.gold[tr]).mean()); r[f'oof_acc_gold_self_r{i + 1}'] = float((b == D.gold[tr]).mean())
    sp, ss = mp.suspect, ms.suspect
    r.update(n_susp_proxy=int(sp.sum()), n_susp_self=int(ss.sum()), jaccard_suspect=float((sp & ss).sum() / max(1, (sp | ss).sum())),
             refined_acc_proxy=float((mp.Y_final.argmax(1) == D.gold[tr]).mean()), refined_acc_self=float((ms.Y_final.argmax(1) == D.gold[tr]).mean()),
             refined_agree=float((mp.Y_final.argmax(1) == ms.Y_final.argmax(1)).mean()))
    for nm, m in [('proxy', mp), ('self', ms)]:
        P = {'clean': m.predict_proba([D.texts[i] for i in te]).argmax(1)}
        for s, p in P.items():
            mm = metrics(D.gold[te], p); r[f'f1_{nm}_{s}'] = mm['f1']; r[f'acc_{nm}_{s}'] = mm['acc']
    rows.append(r); pd.DataFrame(rows).to_csv(out_f, index=False)
    print(json.dumps({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in r.items() if 'clean' in k_ or 'agree' in k_ or 'jacc' in k_ or 'sec' in k_}), flush=True)
