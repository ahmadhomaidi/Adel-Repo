"""R2 / Reviewer B1 — human audit of training augmentations (protocol + scoring).
sample : draws n=100 augmentation variants (stratified by the gold class of the source review: 34 pos / 33 neu / 33 neg;
         variants identical to their source are excluded; seed 2026) and writes an annotation workbook in which two
         annotators judge, for each (source, variant) pair, whether the variant preserves the sentiment of the source.
         The class of the source is NOT shown to the annotators.
score  : reads the two completed sheets and reports the preservation rate (overall and per class) with Wilson 95% CI
         and Cohen's kappa between the two auditors.
usage  : python r2/r2_aug_human_audit.py sample        -> ../annotation/aug_audit_n100.xlsx
         python r2/r2_aug_human_audit.py score A.xlsx B.xlsx
"""
import os, sys, random, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
H = os.path.dirname(os.path.abspath(__file__)); OUTX = os.path.join(H, '..', '..', 'annotation', 'aug_audit_n100.xlsx')
OPTS = '"same sentiment,changed sentiment,unintelligible"'
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h
if sys.argv[1] == 'sample':
    import data as D
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    rng = random.Random(2026); rows = []
    for c, n in [(0, 34), (1, 33), (2, 33)]:
        cand = [(i, j) for i in range(D.N) if D.gold[i] == c for j, v in enumerate(D.POOL[D.texts[i]]) if v.strip().lower() != D.texts[i].strip().lower()]
        for i, j in rng.sample(cand, n): rows.append(dict(source_id=int(D.d.id[i]) if 'id' in D.d else i, source_class=['positive', 'neutral', 'negative'][c], variant_no=j, source=D.texts[i], variant=D.POOL[D.texts[i]][j]))
    rng.shuffle(rows); key = pd.DataFrame(rows); key.insert(0, 'item', range(1, len(key) + 1))
    key.to_csv(OUTX.replace('.xlsx', '_key.csv'), index=False)          # class key kept separately from the sheet
    wb = Workbook(); ws = wb.active; ws.title = 'audit'; ws.append(['item', 'source review', 'augmented variant', 'judgement', 'note'])
    for r in key.itertuples(): ws.append([r.item, r.source, r.variant, '', ''])
    dv = DataValidation(type='list', formula1=OPTS); ws.add_data_validation(dv); dv.add('D2:D101')
    ws.column_dimensions['B'].width = ws.column_dimensions['C'].width = 70
    g = wb.create_sheet('guideline'); g.append(['Judge only whether the augmented variant expresses the SAME sentiment (positive / neutral / negative) as the source review. Ignore spelling. Choose "unintelligible" if the variant cannot be understood.'])
    wb.save(OUTX); print('written', OUTX, len(key))
else:
    key = pd.read_csv(OUTX.replace('.xlsx', '_key.csv'))
    NORM = {'same': 'same sentiment', 'same sentiment': 'same sentiment', 'different': 'changed sentiment', 'changed': 'changed sentiment',
            'changed sentiment': 'changed sentiment', 'unintelligible': 'unintelligible'}
    rd = lambda f: pd.read_excel(f).set_index('item').judgement.astype(str).str.strip().str.lower().map(NORM)
    A = rd(sys.argv[2]); B = rd(sys.argv[3]); assert A.notna().all() and B.notna().all(), 'unknown judgement value'
    from sklearn.metrics import cohen_kappa_score
    k = key.set_index('item'); k['a'] = A; k['b'] = B; k['pres'] = (k.a == 'same sentiment') & (k.b == 'same sentiment')
    print('kappa', round(cohen_kappa_score(k.a, k.b), 3))
    import json; out = {'kappa': float(cohen_kappa_score(k.a, k.b)), 'agreement': float((k.a == k.b).mean()), 'counts_A': k.a.value_counts().to_dict(), 'counts_B': k.b.value_counts().to_dict()}
    for crit, col in [('both auditors', 'pres'), ('auditor A', 'pa'), ('auditor B', 'pb')]:
        k['pa'] = k.a == 'same sentiment'; k['pb'] = k.b == 'same sentiment'
        for name, g in [('all', k)] + list(k.groupby('source_class')):
            n = len(g); s = int(g[col].sum()); lo, hi = wilson(s, n); out[f'{crit}|{name}'] = dict(k=s, n=n, rate=s / n, lo=lo, hi=hi)
            print(f'{crit:13s} {name:9s} preserved {s}/{n} = {s / n:.3f} [{lo:.3f}, {hi:.3f}]')
    nonpres = k[~k.pres][['source_class', 'a', 'b', 'source', 'variant']]; print(nonpres.to_string())
    nonpres.to_csv(os.path.join(H, '..', '..', 'results', 'r2', 'aug_audit_nonpreserved.csv'))
    json.dump(out, open(os.path.join(H, '..', '..', 'results', 'r2', 'aug_audit_result.json'), 'w'), indent=1, default=float)
