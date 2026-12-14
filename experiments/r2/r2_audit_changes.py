"""R2 / Reviewer A6 — audit of label changes made by ADEL-Sent v2 and gold-free mitigation rules.
Part A (transductive, identical setting to Table VII / refine_full.py): ADEL-Sent v2, Hybrid proxy, 5 seeds, all 443
reviews, gold labels NOT used by the method. Every class change is classified post hoc as
   fixed (teacher wrong -> gold), broken (teacher correct -> wrong) or wrong->wrong (teacher wrong -> another wrong class),
so that changed = fixed + broken + wrong->wrong holds exactly. Broken changes are grouped by transition, rating
bucket, teacher confidence, evidence type and text length.
Part B: gold-free mitigation rules applied after the loop (revert a change to the teacher label if the rule fails).
These rules are DIAGNOSTICS: they were defined after the frozen protocol, are not used in Tables VIII-XI, and gold labels
are used only to score them.
usage (from experiments/): python r2/r2_audit_changes.py
"""
import os, sys, json, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from common import make_student
from adel_r2 import ADELSentR2, tech_flags
from sklearn.metrics import f1_score, accuracy_score
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'r2')
make = make_student('hybrid'); g = D.gold; t = D.Q.argmax(1); conf = D.Q.max(1); N = D.N
CL = ['Pos', 'Neu', 'Neg']; techf = tech_flags(D.texts)
star_lab = np.array([0 if s >= 4 else (1 if s == 3 else 2) for s in D.stars])
RULES = [None, 'margin:0.1', 'margin:0.2', 'margin:0.3', 'margin:0.5', 'double', 'persist', 'starmatch']
items, rules_rows = [], []
for seed in range(5):
    m = ADELSentR2(make, rounds=3, seed=seed, aug_pool=D.POOL, version=2).fit(D.texts, D.Q, D.stars)
    yl = m.Y_final.argmax(1); ch = yl != t
    # first round in which the sample became a suspect, and the evidence present then
    first = np.full(N, -1)
    for r, tr in enumerate(m.trace):
        nw = tr['suspect'] & (first < 0); first[nw] = r
    for i in np.where(ch)[0]:
        tr = m.trace[first[i]] if first[i] >= 0 else m.trace[-1]
        Pf = m.trace[-1]['P'][i]
        items.append(dict(seed=seed, idx=int(i), text=D.texts[i], star=int(D.stars[i]), teacher=CL[t[i]], new=CL[yl[i]], gold=CL[g[i]],
                          outcome='fixed' if yl[i] == g[i] else ('broken' if t[i] == g[i] else 'wrong->wrong'),
                          conf=float(conf[i]), first_round=int(first[i]) + 1,
                          ev_lowconf=bool(tr['low_conf'][i]), ev_star=bool(tr['star_conflict'][i]), ev_gate=bool(tr['gate'][i]),
                          n_evidence=int(tr['low_conf'][i]) + int(tr['star_conflict'][i]) + int(tr['gate'][i]),
                          margin=float(Pf[yl[i]] - Pf[t[i]]), words=len(D.texts[i].split()), tech=bool(techf[i]),
                          star_agrees_new=bool(star_lab[i] == yl[i])))
    for rule in RULES:
        if rule is None: y2 = yl
        else:
            m.mitigate = rule; keep = m.keep_mask(t, yl, conf, star_lab); y2 = np.where(ch & ~keep, t, yl)
        c2 = y2 != t
        rules_rows.append(dict(seed=seed, rule=rule or 'none (v2 as published)', changed=int(c2.sum()), fixed=int((c2 & (y2 == g)).sum()),
                               broken=int((c2 & (t == g)).sum()), wrong2wrong=int((c2 & (t != g) & (y2 != g)).sum()),
                               acc=accuracy_score(g, y2), f1=f1_score(g, y2, average='macro'),
                               neg_recall=float(((y2 == 2) & (g == 2)).sum() / (g == 2).sum())))
    print('seed', seed, 'changed', int(ch.sum()), flush=True)
I = pd.DataFrame(items); I.to_csv(f'{OUT}/audit_changes_items.csv', index=False)
Rr = pd.DataFrame(rules_rows); Rr.to_csv(f'{OUT}/audit_mitigation_seeds.csv', index=False)
pd.set_option('display.width', 200)
print('\n== changed = fixed + broken + wrong->wrong (mean over 5 seeds) ==')
o = I.groupby(['seed', 'outcome']).size().unstack(fill_value=0); o['changed'] = o.sum(1); print(o.mean().round(1))
print('\n== transition x outcome (mean per seed) ==')
tx = I.assign(tr=I.teacher + '->' + I.new).groupby(['tr', 'outcome']).size().unstack(fill_value=0) / 5; print(tx.round(1))
B = I[I.outcome == 'broken']
print('\n== broken: profile ==')
prof = {'n (mean/seed)': len(B) / 5, 'gold class': B.gold.value_counts(normalize=True).round(2).to_dict(),
        'star bucket': B.star.map(lambda s: '4-5' if s >= 4 else ('3' if s == 3 else '1-2')).value_counts(normalize=True).round(2).to_dict(),
        'teacher conf>=.90': round((B.conf >= .9).mean(), 2), 'evidence: low-conf': round(B.ev_lowconf.mean(), 2),
        'evidence: rating conflict': round(B.ev_star.mean(), 2), 'evidence: gate': round(B.ev_gate.mean(), 2),
        '>=2 evidence': round((B.n_evidence >= 2).mean(), 2), 'median words': float(B.words.median()),
        '<=3 words': round((B.words <= 3).mean(), 2), 'median margin': round(B.margin.median(), 3)}
F = I[I.outcome == 'fixed']
prof_f = {'n (mean/seed)': len(F) / 5, 'teacher conf>=.90': round((F.conf >= .9).mean(), 2), 'evidence: rating conflict': round(F.ev_star.mean(), 2),
          '>=2 evidence': round((F.n_evidence >= 2).mean(), 2), 'median words': float(F.words.median()), 'median margin': round(F.margin.median(), 3)}
print(json.dumps(prof, indent=1)); print('fixed:', json.dumps(prof_f))
U = B.drop_duplicates('idx')[['idx', 'star', 'teacher', 'new', 'gold', 'conf', 'margin', 'n_evidence', 'text']]
U['seeds'] = U.idx.map(B.idx.value_counts()); print('\nunique broken reviews', len(U)); print(U.sort_values('seeds', ascending=False).head(15).to_string())
S = Rr.groupby('rule', sort=False)[['changed', 'fixed', 'broken', 'wrong2wrong', 'acc', 'f1', 'neg_recall']].mean()
S['net'] = S.fixed - S.broken; S['broken_per_fixed'] = S.broken / S.fixed
print('\n== gold-free mitigation rules (mean of 5 seeds) =='); print(S.round(3).to_string())
S.to_csv(f'{OUT}/audit_mitigation_summary.csv')
json.dump(dict(broken_profile=prof, fixed_profile=prof_f), open(f'{OUT}/audit_profile.json', 'w'), indent=1, default=float)
