"""Shared helpers: students, outer splits, synthetic noise models, metrics."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
import data as D
from students import TfidfLR, EmbLR, HybridLR

_E = None
def embedder():
    global _E
    if _E is None: _E = D.get_cached_embedder()
    return _E

def make_student(name):
    if name == 'tfidf': return lambda: TfidfLR()
    if name == 'emb':   return lambda: EmbLR(embedder())
    if name == 'hybrid':return lambda: HybridLR(embedder())
    raise ValueError(name)

def outer_splits(rep):
    """Stratified 5-fold on gold labels; repetition `rep` uses random_state=100+rep (rep 0 = original split)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
    return list(skf.split(np.zeros(D.N), D.gold))

# ---------------- synthetic noise models (applied to TRAINING-fold teacher outputs only) -------------
def _conf_onehot(c): return np.eye(3)[c] * .9 + .05

def add_noise(Qtr, cond, rng):
    Qn = Qtr.copy(); y = Qtr.argmax(1); n = len(Qn)
    if cond == 'none': return Qn
    if cond in ('N2U40', 'U2N40'):                    # class-dependent: negative->neutral or neutral->negative
        src, dst = (2, 1) if cond == 'N2U40' else (1, 2)
        cand = np.where(y == src)[0]; idx = rng.choice(cand, int(round(.4 * len(cand))), replace=False)
        for i in idx: Qn[i] = _conf_onehot(dst)
        return Qn
    if cond.startswith('U'):                          # uniform (class-independent) flips, confident teacher
        rate = int(cond[1:]) / 100; idx = rng.choice(n, int(rate * n), replace=False)
        for i in idx: Qn[i] = _conf_onehot(rng.choice([c for c in range(3) if c != y[i]]))
        return Qn
    if cond == 'FD20':                                # feature-dependent: least-confident 20% -> 2nd-best class
        idx = np.argsort(Qtr.max(1))[:int(.2 * n)]
        for i in idx:
            o = np.argsort(-Qtr[i]); Qn[i, o[0]], Qn[i, o[1]] = Qtr[i, o[1]], Qtr[i, o[0]]
        return Qn
    raise ValueError(cond)

def metrics(y, p):
    return dict(f1=f1_score(y, p, average='macro', labels=[0, 1, 2]), acc=accuracy_score(y, p))

TEST_SPLITS = ['clean', 'typo', 'emoji', 'codemix', 'regional']
def evaluate(model, te, splits=TEST_SPLITS):
    out = {}
    for s in splits:
        tt = [D.TEST_VARIANTS[s][i] for i in te]
        out[s] = model.predict_proba(tt).argmax(1)
    return out
