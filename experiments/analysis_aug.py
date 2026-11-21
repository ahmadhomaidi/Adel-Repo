import os
"""Augmentation & perturbation validity (Reviewer B): label preservation measured by
(a) the IndoBERT teacher and (b) a gold-trained embedding classifier (cross-fitted, 5-fold),
comparing the prediction on each transformed text with the prediction on its source text.
Also: teacher zero-shot macro-F1 on every test perturbation type, and illustrative examples."""
import random, json, warnings, numpy as np, pandas as pd, torch, re
warnings.filterwarnings('ignore')
import data as D
from adel_core import FORMAL2INFORMAL, _typo, perturb
from common import embedder
from students import EmbLR
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(os.environ.get('INDOBERT_TEACHER', 'mdhugol/indonesia-bert-sentiment-classification'))
T = AutoModelForSequenceClassification.from_pretrained(os.environ.get('INDOBERT_TEACHER', 'mdhugol/indonesia-bert-sentiment-classification')).eval()
def teacher(tt):
    out = []
    with torch.no_grad():
        for i in range(0, len(tt), 32):
            b = tok([re.sub(r'\s+', ' ', x).strip() for x in tt[i:i + 32]], padding=True, truncation=True, max_length=128, return_tensors='pt')
            out.append(torch.softmax(T(**b).logits, -1).numpy())
    return np.vstack(out).argmax(1)

res = {}
t0 = D.Q.argmax(1)
# teacher on test perturbations
for op in ['typo', 'emoji', 'codemix', 'regional']:
    p = teacher(D.TEST_VARIANTS[op])
    res[f'teacher_f1_{op}'] = f1_score(D.gold, p, average='macro'); res[f'teacher_keep_{op}'] = float((p == t0).mean())
    res[f'changed_{op}'] = D.changed_frac(op)
res['teacher_f1_clean'] = f1_score(D.gold, t0, average='macro')
# gold-trained cross-fitted embedding classifier
E = embedder(); oracle = np.zeros(D.N, int); fold_of = np.zeros(D.N, int); models = {}
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(D.N), D.gold)):
    m = EmbLR(E).fit([D.texts[i] for i in tr], np.eye(3)[D.gold[tr]], np.ones(len(tr))); models[k] = m; fold_of[te] = k
    oracle[te] = m.predict_proba([D.texts[i] for i in te]).argmax(1)
def oracle_pred(texts_by_src):   # texts_by_src: list of (src_idx, text)
    return np.array([models[fold_of[i]].predict_proba([t]).argmax(1)[0] for i, t in texts_by_src])
for op in ['typo', 'emoji', 'codemix', 'regional']:
    p = oracle_pred(list(enumerate(D.TEST_VARIANTS[op]))); res[f'oracle_keep_{op}'] = float((p == oracle).mean())
# training augmentation pool
pairs = [(i, a) for i, t in enumerate(D.texts) for a in D.POOL[t]]
src = np.array([i for i, _ in pairs]); aug = [a for _, a in pairs]
pt = teacher(aug); po = oracle_pred(pairs)
res['aug_n'] = len(aug)
res['aug_teacher_keep'] = float((pt == t0[src]).mean()); res['aug_oracle_keep'] = float((po == oracle[src]).mean())
for c, nm in enumerate(['pos', 'neu', 'neg']):
    m = D.gold[src] == c
    res[f'aug_teacher_keep_{nm}'] = float((pt[m] == t0[src][m]).mean()); res[f'aug_oracle_keep_{nm}'] = float((po[m] == oracle[src][m]).mean())
res['aug_identical_frac'] = float(np.mean([a.lower() == D.texts[i].lower() for i, a in pairs]))
# per-operator illustration
rng = random.Random(3)
ex_src = ['Aplikasi ini sangat membantu untuk bayar tagihan', 'Kenapa tidak bisa login padahal sudah daftar', 'Terima kasih, mantap aplikasinya']
examples = []
for s in ex_src:
    t = s.lower(); sl = t
    for f, infs in FORMAL2INFORMAL.items():
        if re.search(r'\b' + f + r'\b', sl): sl = re.sub(r'\b' + f + r'\b', infs[0], sl)
    ws = t.split()
    examples.append(dict(source=s, slang=sl, typo=' '.join(_typo(w, rng) if len(w) > 4 and j % 2 == 0 else w for j, w in enumerate(ws)),
                         drop=' '.join(w for j, w in enumerate(ws) if j != 2), elong=' '.join(w + w[-1] * 2 if j == len(ws) - 1 else w for j, w in enumerate(ws)),
                         combined=perturb(s, random.Random(11)),
                         test_typo=D.TEST_OPS['typo'](s, random.Random(5)), test_emoji=D.TEST_OPS['emoji'](s, random.Random(5)),
                         test_codemix=D.TEST_OPS['codemix'](s, random.Random(1)), test_regional=D.TEST_OPS['regional'](s, random.Random(1))))
res['examples'] = examples
# examples of label changes under augmentation (teacher)
chg = np.where(pt != t0[src])[0][:15]
res['aug_label_change_examples'] = [dict(src=D.texts[src[j]], aug=aug[j], teacher_src=int(t0[src[j]]), teacher_aug=int(pt[j]), gold=int(D.gold[src[j]])) for j in chg]
json.dump(res, open('res/aug_analysis.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))
