"""Collects every result file into results.json (numbers + table cells used by the manuscript builder)."""
import json, glob, os, sys, platform, numpy as np, pandas as pd
from stats_utils import summarize, compare, holm, mixed_model, corrected_ci
import data as D
from adel_core import empirical_table
OUT = {}
f3 = lambda x: f'{x:.3f}'
f2 = lambda x: f'{x:.2f}'
f1 = lambda x: f'{x:.1f}'
pv = lambda p: ('< 0.001' if p < .001 else f3(p))
STU = {'tfidf': 'TF-IDF + LR', 'emb': 'Emb. IndoBERT + LR', 'hybrid': 'Hybrid'}
METHODS = ['Silver-hard', 'Silver-hard + CB', 'CL', 'Co-teaching', 'DivideMix-lite', 'ADEL-Sent v1', 'ADEL-Sent v2']
CONDS = ['none', 'U10', 'U20', 'U30', 'N2U40', 'U2N40', 'FD20']
CN = {'none': 'Alami', 'U10': 'Acak 10%', 'U20': 'Acak 20%', 'U30': 'Acak 30%', 'N2U40': 'Neg→Net 40%', 'U2N40': 'Net→Neg 40%', 'FD20': 'Bergantung fitur 20%'}

# ---------------- environment ----------------
import torch, transformers, sklearn, cleanlab
OUT['env'] = dict(python=platform.python_version(), torch=torch.__version__.split('+')[0], transformers=transformers.__version__, sklearn=sklearn.__version__, cleanlab=cleanlab.__version__)

# ---------------- annotation ----------------
from sklearn.metrics import cohen_kappa_score
d = D.d
a1, a2, g = d.gold_a1, d.gold_a2, d.label_gold
dis = d[a1 != a2]; conf = (d.gold_conf1 == 'Yakin') & (d.gold_conf2 == 'Yakin')
OUT['ann'] = dict(kappa=f3(cohen_kappa_score(a1, a2)), po=f3((a1 == a2).mean()),
                  kpos=f3(cohen_kappa_score(a1 == 'positive', a2 == 'positive')), kneu=f3(cohen_kappa_score(a1 == 'neutral', a2 == 'neutral')),
                  kneg=f3(cohen_kappa_score(a1 == 'negative', a2 == 'negative')), kconf=f3(cohen_kappa_score(a1[conf], a2[conf])), nconf=int(conf.sum()),
                  ndis=len(dis), pdis=f1(100 * len(dis) / len(d)), toA1=int((dis.label_gold == dis.gold_a1).sum()), toA2=int((dis.label_gold == dis.gold_a2).sum()),
                  toOther=int(((dis.label_gold != dis.gold_a1) & (dis.label_gold != dis.gold_a2)).sum()),
                  neuneg=int(((a1 == 'neutral') & (a2 == 'negative')).sum()), posneu=int(((a1 == 'positive') & (a2 == 'neutral')).sum()))
t = D.Q.argmax(1)
OUT['n'] = dict(negHighStar=int(((D.gold == 2) & (D.stars >= 4)).sum()))
emp = empirical_table(D.stars, t, alpha=0)
OUT.setdefault('text', {})['empPrior'] = '; '.join(f'{lab}: ({", ".join(f2(x) for x in emp[b])})' for b, lab in [('hi', 'bintang 4–5'), ('mid', 'bintang 3'), ('lo', 'bintang 1–2')])

# ---------------- main light-student results ----------------
main = pd.concat([pd.read_csv(f) for f in glob.glob('res/main_*_r01234.csv')], ignore_index=True)
OUT['main_available'] = sorted(main.student.unique().tolist())
clean = main[main.split == 'clean']
main[main.cond == 'none'].to_csv('res/main_all_none.csv', index=False)
S = summarize(clean, by=('student', 'cond', 'model'))
S.to_csv('res/summary_main.csv', index=False)
ref = summarize(clean[clean.model.isin(['Teacher (zero-shot)', 'Star heuristic', 'Gold-trained (upper bound)'])], by=('student', 'model'))
OUT['ref'] = {f'{r.student}|{r.model}': dict(mean=r['mean'], lo=r.ci_lo, hi=r.ci_hi, sd_seed=r.sd_seed) for _, r in ref.iterrows()}
OUT['main'] = {f'{r.student}|{r.cond}|{r.model}': dict(mean=r['mean'], lo=r.ci_lo, hi=r.ci_hi, sd_fold=r.sd_fold, sd_seed=r.sd_seed) for _, r in S.iterrows()}
# paired comparisons ADEL v2 vs each method per student x cond (Holm within student)
cmp = []
for st in clean.student.unique():
    rows = []
    for c in CONDS:
        cc = clean[(clean.student == st) & (clean.cond == c)]
        if cc.empty: continue
        for b in [m for m in METHODS if m != 'ADEL-Sent v2']:
            if (cc.model == b).any(): rows.append(dict(student=st, cond=c, **compare(cc, 'ADEL-Sent v2', b)))
    if rows:
        p = holm([r['p'] for r in rows])
        for r, q in zip(rows, p): r['p_holm'] = q
        cmp += rows
CMP = pd.DataFrame(cmp); CMP.to_csv('res/compare_main.csv', index=False)
OUT['cmp'] = {f'{r.student}|{r.cond}|{r.b}': dict(diff=r['diff'], lo=r.ci_lo, hi=r.ci_hi, p=r.p, p_holm=r.p_holm, dz=r.dz, wins=r.wins, J=r.J, pw=r.wilcoxon_p_naive) for _, r in CMP.iterrows()}
# mixed models (noisy synthetic conditions only and all)
mm = {}
for st in clean.student.unique():
    cc = clean[(clean.student == st) & clean.model.isin(METHODS)]
    try:
        M = mixed_model(cc); mm[st] = {r.term: dict(coef=r.coef, lo=r.ci_lo, hi=r.ci_hi, p=r.p) for _, r in M.iterrows()}
    except Exception as e: mm[st] = str(e)
OUT['mixed'] = mm
# refined label accuracy inside folds
rl = clean[clean.model.str.startswith('ADEL')].groupby(['student', 'cond', 'model']).refined_label_acc.mean()
OUT['refined_infold'] = {f'{a}|{b}|{c}': v for (a, b, c), v in rl.items()}
tl = clean[clean.model == 'Silver-hard'].groupby(['student', 'cond']).train_label_err.mean()
OUT['train_err'] = {f'{a}|{b}': v for (a, b), v in tl.items()}
# robustness: mean per split for cond none
rob = main[main.cond == 'none'].groupby(['student', 'model', 'split']).f1.mean()
OUT['rob'] = {f'{a}|{b}|{c}': v for (a, b, c), v in rob.items()}

# ---------------- ablation / prior / sensitivity ----------------
abl = [pd.read_csv(f) for f in glob.glob('res/ablate_*.csv')]
if abl:
    A = pd.concat(abl, ignore_index=True)
    A = A.drop_duplicates(['student', 'config', 'cond', 'rep', 'fold'])
    SA = A.groupby(['student', 'config', 'cond']).agg(f1=('f1', 'mean'), f1_dev=('f1_dev', 'mean'), lab=('refined_label_acc', 'mean'), n=('f1', 'size')).reset_index()
    SA.to_csv('res/summary_ablate.csv', index=False)
    OUT['abl'] = {f'{r.student}|{r.config}|{r.cond}': dict(f1=r.f1, dev=r.f1_dev, lab=r.lab, n=int(r.n)) for _, r in SA.iterrows()}
    # paired deltas vs full v2 with corrected CI
    dl = []
    for (st, c), gdf in A.groupby(['student', 'cond']):
        base = 'v2 (full)' if (gdf.config == 'v2 (full)').any() else ('prior=default' if (gdf.config == 'prior=default').any() else 'default (v2)')
        for cfg in gdf.config.unique():
            if cfg == base: continue
            r = compare(gdf.rename(columns={'config': 'model'}), cfg, base)
            dl.append(dict(student=st, cond=c, config=cfg, base=base, diff=r['diff'], lo=r['ci_lo'], hi=r['ci_hi'], p=r['p']))
    DL = pd.DataFrame(dl); DL.to_csv('res/ablate_deltas.csv', index=False)
    OUT['abl_delta'] = {f'{r.student}|{r.cond}|{r.config}': dict(diff=r['diff'], lo=r.lo, hi=r.hi, p=r.p, base=r.base) for _, r in DL.iterrows()}

# ---------------- transductive refinement ----------------
if os.path.exists('res/refine_full.csv'):
    RF = pd.read_csv('res/refine_full.csv')
    OUT['refine'] = {str(k): v for k, v in RF.groupby('method')[['acc', 'f1', 'kappa', 'changed', 'fixed', 'broken', 'neg_recall', 'suspect_precision', 'n_suspect_final']].agg(['mean', 'std']).round(4).to_dict().items()}
    H = pd.read_csv('res/refine_full_history.csv'); OUT['refine_hist'] = H.groupby(['method', 'round'])[['n_suspect', 'oof_err', 'n_aug_src', 'n_lowconf', 'n_star']].mean().round(2).reset_index().to_dict('records')

# ---------------- augmentation analysis ----------------
if os.path.exists('res/aug_analysis.json'): OUT['aug'] = json.load(open('res/aug_analysis.json'))

# ---------------- IndoBERT-FT ----------------
old = []
for f, ren in [('res/results_gold_bert_n0.0_0.2_f01234_v1.csv', {'IndoBERT-FT silver-hard (standar)': 'Silver-hard', 'ADEL-Sent (IndoBERT-FT)': 'ADEL-Sent v1', 'Teacher IndoBERT (zero-shot)': 'Teacher (zero-shot)'}),
               ('res/results_gold_bert_n0.0_0.2_f01234_v2.csv', {'ADEL-Sent v2 (IndoBERT-FT)': 'ADEL-Sent v2'})]:
    if os.path.exists(f):
        o = pd.read_csv(f); o['model'] = o.model.map(ren); o['cond'] = o.noise.map({0.0: 'none', 0.2: 'U20'}); o['rep'] = 0; old.append(o)
newb = [pd.read_csv(f) for f in glob.glob('res/bert_r*.csv')]
if old or newb:
    BB = pd.concat(old + newb, ignore_index=True)[['model', 'cond', 'rep', 'fold', 'split', 'f1', 'acc']].drop_duplicates(['model', 'cond', 'rep', 'fold', 'split'])
    BB.to_csv('res/bert_all.csv', index=False)
    bc = BB[BB.split == 'clean']
    SB = summarize(bc, by=('cond', 'model')); OUT['bert'] = {f'{r.cond}|{r.model}': dict(mean=r['mean'], lo=r.ci_lo, hi=r.ci_hi, J=int(r.J), sd_seed=r.sd_seed) for _, r in SB.iterrows()}
    SBp = BB[BB.split == 'perturbed'].groupby(['cond', 'model']).f1.mean(); OUT['bert_pert'] = {f'{a}|{b}': v for (a, b), v in SBp.items()}
    bcmp = {}
    for c in bc.cond.unique():
        cc = bc[bc.cond == c]
        for b in cc.model.unique():
            if b != 'ADEL-Sent v2' and (cc.model == 'ADEL-Sent v2').any():
                r = compare(cc, 'ADEL-Sent v2', b); bcmp[f'{c}|{b}'] = dict(diff=r['diff'], lo=r['ci_lo'], hi=r['ci_hi'], p=r['p'], wins=r['wins'], J=r['J'])
    OUT['bert_cmp'] = bcmp
for f in glob.glob('res/bertself_*.csv'):
    OUT.setdefault('bertself', []).extend(pd.read_csv(f).to_dict('records'))

json.dump(OUT, open('res/results_raw.json', 'w'), indent=1, default=float)
print('ok', list(OUT.keys()))
