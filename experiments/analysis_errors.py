"""Error analysis (Reviewer A#6): technical complaints vs. neutral; correct/incorrect examples.
Uses saved outer-test predictions (natural-noise condition) of exp_main.py; per review, the majority vote over the
5 repetitions is used."""
import json, re, glob, numpy as np, pandas as pd
import data as D
C = ['positive', 'neutral', 'negative']
TECH = re.compile(r'login|log in|masuk|daftar|regist|verifik|kode|otp|error|eror|gagal|update|apdet|password|pasword|sandi|tidak bisa|gak bisa|gk bisa|ga bisa|gabisa|nggak bisa|tdk bisa|blm bisa|belum bisa|lemot|lambat|loading|muncul|aktivasi|nomor|nomer', re.I)
tech = np.array([bool(TECH.search(t)) for t in D.texts])
t = D.Q.argmax(1); g = D.gold
out = {'n_tech': int(tech.sum()), 'n_tech_neg': int((tech & (g == 2)).sum()), 'n_tech_neu': int((tech & (g == 1)).sum())}
neg_as_neu = (g == 2) & (t == 1)
out['teacher_neg_as_neu'] = int(neg_as_neu.sum()); out['teacher_neg_as_neu_tech'] = int((neg_as_neu & tech).sum())
out['teacher_neg_as_neu_highstar'] = int((neg_as_neu & (D.stars >= 3)).sum())
out['teacher_neg_as_neu_conf90'] = int((neg_as_neu & (D.Q.max(1) >= .9)).sum())
out['teacher_neg_recall_tech'] = float(((t == 2) & (g == 2) & tech).sum() / ((g == 2) & tech).sum())
rows = []
for f in glob.glob('res/main_*_r01234_preds.json'):
    for r in json.load(open(f)):
        if r['cond'] != 'none': continue
        for i, p in zip(r['idx'], r['pred']): rows.append((r['student'], r['model'], r['rep'], i, p))
P = pd.DataFrame(rows, columns=['student', 'model', 'rep', 'idx', 'pred'])
vote = P.groupby(['student', 'model', 'idx']).pred.agg(lambda s: np.bincount(s, minlength=3).argmax()).unstack(level=[0, 1])
res = {}
for col in vote.columns:
    v = vote[col].reindex(range(D.N)).values
    m_neg = g == 2; m_tn = m_neg & tech
    res['|'.join(col)] = dict(neg_recall=float((v[m_neg] == 2).mean()), tech_neg_recall=float((v[m_tn] == 2).mean()),
                              neg_as_neu=int(((v == 1) & m_neg).sum()), teacher_err_fixed=int(((v == g) & (t != g)).sum()),
                              teacher_correct_broken=int(((v != g) & (t == g)).sum()), neutral_precision=float((g[v == 1] == 1).mean()))
out['by_model'] = res
# examples (Hybrid student, natural noise)
key = lambda m: ('hybrid', m) if ('hybrid', m) in vote.columns else ('emb', m)
ex = []
v2 = vote[key('ADEL-Sent v2')].reindex(range(D.N)).values; sh = vote[key('Silver-hard')].reindex(range(D.N)).values
gt = vote[key('Gold-trained (upper bound)')].reindex(range(D.N)).values
cats = {'fixed': (t != g) & (v2 == g), 'still_wrong': (t != g) & (v2 != g), 'broken': (t == g) & (v2 != g)}
for cat, m in cats.items():
    idx = np.where(m & ((g == 2) | (t == 2) | (v2 == 2) | tech))[0][:6]
    for i in idx:
        ex.append(dict(cat=cat, text=D.texts[i], star=int(D.stars[i]), gold=C[g[i]], teacher=C[t[i]], teacher_conf=float(D.Q[i].max()),
                       silver_hard=C[sh[i]], adel_v2=C[v2[i]], gold_trained=C[gt[i]]))
out['examples'] = ex
out['cat_counts'] = {k: int(v.sum()) for k, v in cats.items()}
json.dump(out, open('res/error_analysis.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != 'examples'}, indent=1)[:3000])
for e in ex: print(e)
