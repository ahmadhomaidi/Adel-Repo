"""
ADEL-Sent — Adaptive Error-Driven Learning for Robust Indonesian Sentiment Analysis
Core implementation (student-agnostic), revision R1.

Changes vs. the submitted version (behaviour of v1/v2 is unchanged):
  * v2 components can be toggled individually: small-loss gate (`gate`), weight cap (`w_clip`),
    and the v2 augmentation rule (`aug_rule`), for the isolated ablation requested by Reviewer B.
  * Rating prior is configurable (`prior`): 'default', 'weak', 'strong', 'uniform', 'empirical'
    (estimated from teacher labels within the training fold), or disabled via use_star=False.
  * Every quantity is computed from the data passed to fit() only (outer training fold);
    no gold label is ever passed to this class.
"""
import re, random
import numpy as np
from sklearn.model_selection import StratifiedKFold

CLASSES = ['positive', 'neutral', 'negative']
C2I = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)

# ---------------- rating prior ----------------
PRIORS = {
    'default': {'hi': [0.70, 0.20, 0.10], 'mid': [0.25, 0.50, 0.25], 'lo': [0.10, 0.30, 0.60]},
    'strong':  {'hi': [0.85, 0.10, 0.05], 'mid': [0.15, 0.70, 0.15], 'lo': [0.05, 0.15, 0.80]},
}
PRIORS['weak'] = {k: list(0.5 * np.array(v) + 0.5 / 3) for k, v in PRIORS['default'].items()}
PRIORS['uniform'] = {k: [1 / 3] * 3 for k in PRIORS['default']}

def bucket(star):
    return 'hi' if star >= 4 else ('mid' if star == 3 else 'lo')

def star_prior(star, mode='default', table=None):
    if mode == 'empirical':
        return np.asarray(table[bucket(star)])
    return np.asarray(PRIORS[mode][bucket(star)])

def empirical_table(stars, teacher_labels, alpha=1.0):
    """P(teacher label | star bucket) with Laplace smoothing, estimated on the training fold only."""
    tab = {}
    for b in ('hi', 'mid', 'lo'):
        m = np.array([bucket(s) == b for s in stars])
        cnt = np.bincount(teacher_labels[m], minlength=K) + alpha
        tab[b] = list(cnt / cnt.sum())
    return tab

def star_label(star):
    """Rating-implied class (used for the conflict trigger): 4-5 -> pos, 3 -> neu, 1-2 -> neg."""
    return {'hi': 0, 'mid': 1, 'lo': 2}[bucket(star)]

# ---------------- augmentation / informal perturbation ----------------
FORMAL2INFORMAL = {'tidak': ['gak', 'gk', 'tdk', 'ga', 'nggak'], 'yang': ['yg'], 'dengan': ['dg', 'dgn'],
    'untuk': ['utk', 'buat'], 'sudah': ['udh', 'sdh', 'udah'], 'belum': ['blm', 'blom'], 'bisa': ['bs', 'bsa'],
    'saya': ['sy', 'aku', 'aq'], 'kalau': ['klo', 'kalo'], 'bagaimana': ['gimana', 'gmn', 'gmna'],
    'banget': ['bgt', 'bngt'], 'sangat': ['sngt', 'sgt'], 'aplikasi': ['apk', 'app', 'aplikasinya'],
    'terima kasih': ['makasih', 'trims', 'mksh'], 'karena': ['krn', 'karna'], 'mantap': ['mantul', 'mantab', 'mantaap'],
    'membantu': ['mmbantu', 'bantu bgt'], 'bagus': ['bgus', 'baguss'], 'lagi': ['lg'], 'juga': ['jg'], 'tapi': ['tp']}
KEYB = 'qwertyuiopasdfghjklzxcvbnm'

def _typo(w, rng):
    if len(w) < 4: return w
    i = rng.randrange(1, len(w) - 1)
    op = rng.random()
    if op < .33: return w[:i] + w[i + 1] + w[i] + w[i + 2:]          # swap
    if op < .66: return w[:i] + w[i + 1:]                              # delete
    return w[:i] + rng.choice(KEYB) + w[i:]                            # insert

def perturb(text, rng, p_slang=.5, p_typo=.12, p_drop=.08, p_elong=.1):
    """Training-time augmentation: slang substitution (p=.5 per matched lexicon entry), then per token:
    drop (p=.08, never the first token), typo (p=.12; swap/delete/insert), elongation (p=.10)."""
    t = text.lower()
    for f, infs in FORMAL2INFORMAL.items():
        if f in t and rng.random() < p_slang:
            t = re.sub(r'\b' + f + r'\b', rng.choice(infs), t)
    out = []
    for w in t.split():
        r = rng.random()
        if r < p_drop and len(out) > 0: continue
        if r < p_drop + p_typo: w = _typo(w, rng)
        if rng.random() < p_elong and w[-1:].isalpha(): w = w + w[-1] * rng.randint(1, 3)
        out.append(w)
    return ' '.join(out) if out else text

# Test-time perturbation (different operators from training augmentation to avoid leakage)
def perturb_test(text, rng, level=.3):
    ws = text.split(); out = []
    for w in ws:
        r = rng.random()
        if r < level * .4 and len(w) > 3:
            w = w[0] + re.sub('[aiueo]', '', w[1:])                  # vowel deletion
        elif r < level * .7 and len(w) > 3:
            i = rng.randrange(1, len(w) - 1); w = w[:i] + w[i + 1] + w[i] + w[i + 2:]   # swap
        elif r < level:
            w = w.upper() if rng.random() < .5 else w + w[-1] * 3   # capitalisation / elongation
        out.append(w)
    return ' '.join(out)

# ---------------- ADEL-Sent ----------------
class ADELSent:
    """Algorithm 1 in the manuscript. `version` sets defaults: v1 = no gate, no cap, v1 aug rule;
    v2 = gate (q=.15) + cap (2.0) + v2 aug rule. Individual flags override the version defaults."""
    def __init__(self, make_student, rounds=3, inner_folds=4, lam=.5, tau_conf=.90, eta=.6,
                 gamma=1.0, n_aug=2, aug_weight=.5, use_reweight=True, use_correction=True,
                 use_aug=True, use_star=True, use_classbal=True, seed=0, verbose=False,
                 make_final=None, aug_pool=None, version=1, q_gate=.15, w_clip=2.0,
                 gate=None, cap=None, aug_rule=None, prior='default', use_conf=True, oof_hook=None):
        self.__dict__.update(locals()); del self.__dict__['self']
        if self.gate is None: self.gate = version >= 2
        if self.cap is None: self.cap = version >= 2
        if self.aug_rule is None: self.aug_rule = 2 if version >= 2 else 1

    def _cb(self, Y, w):
        if not self.use_classbal: return w
        mass = (Y * w[:, None]).sum(0) + 1e-6
        cw = mass.sum() / (K * mass)
        return w * (Y * cw[None, :]).sum(1)

    def _augment(self, texts, Y, w, idx, rng):
        at, aY, aw = [], [], []
        for i in idx:
            for _ in range(self.n_aug):
                a = rng.choice(self.aug_pool[texts[i]]) if self.aug_pool else perturb(texts[i], rng)
                at.append(a); aY.append(Y[i]); aw.append(w[i] * self.aug_weight)
        return at, np.array(aY).reshape(-1, K), np.array(aw)

    def fit(self, texts, teacher_probs, stars):
        rng = random.Random(self.seed)
        texts = list(texts); n = len(texts)
        Q = np.asarray(teacher_probs, float)
        conf = Q.max(1)
        Y = np.eye(K)[Q.argmax(1)]                       # silver hard labels (teacher)
        table = empirical_table(stars, Q.argmax(1)) if self.prior == 'empirical' else None
        S = np.vstack([star_prior(s, self.prior, table) for s in stars])
        star_lab = np.array([star_label(s) for s in stars])
        w = np.ones(n); E = np.zeros(n)
        self.history = []; self.oof = []
        aug_idx = []; suspect = np.zeros(n, bool)
        for r in range(self.rounds):
            # (a) out-of-fold student predictions on the training data -> error signal
            yhard = Y.argmax(1)
            strat = yhard if np.bincount(yhard, minlength=K).min() >= self.inner_folds else None
            skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed + r)
            P = np.zeros((n, K))
            for tr, va in skf.split(np.zeros(n), yhard if strat is not None else np.zeros(n)):
                tt, YY, ww = [texts[i] for i in tr], Y[tr], w[tr]
                if self.use_aug and aug_idx:
                    trs = set(tr); ai = [i for i in aug_idx if i in trs]
                    at, aY, aw = self._augment(texts, Y, w, ai, rng)
                    if len(at): tt, YY, ww = tt + at, np.vstack([YY, aY]), np.concatenate([ww, aw])
                m = self.make_student(); m.fit(tt, YY, self._cb(YY, ww))
                P[va] = m.predict_proba([texts[i] for i in va])
            self.oof.append(P.copy())
            if self.oof_hook: self.oof_hook(r, P, Y.copy())
            # (b) per-sample cross-entropy error and EMA memory (E^(1) = e^(1))
            e = -(Y * np.log(P + 1e-9)).sum(1)
            E = self.lam * E + (1 - self.lam) * e if r else e
            disagree = P.argmax(1) != Y.argmax(1)
            # (c) noise suspects: disagreement AND at least one independent piece of evidence (logical OR)
            low_conf = (conf < self.tau_conf) if self.use_conf else np.zeros(n, bool)
            star_conflict = (star_lab != Y.argmax(1)) if self.use_star else np.zeros(n, bool)
            evidence = low_conf | star_conflict
            if self.gate:   # class-wise small-loss gate: top-q EMA error within the current class
                yl = Y.argmax(1); g = np.zeros(n, bool)
                for c in range(K):
                    mc = yl == c
                    if mc.sum() > 3: g[mc] = E[mc] >= np.quantile(E[mc], 1 - self.q_gate)
                evidence = evidence | g
            suspect = disagree & evidence
            # (d) soft label correction with student x rating-prior evidence, renormalised
            n_corr = 0
            if self.use_correction and suspect.any():
                evid = P[suspect] * (S[suspect] if self.use_star else 1.0)
                evid /= evid.sum(1, keepdims=True)
                Y[suspect] = (1 - self.eta) * Y[suspect] + self.eta * evid
                Y /= Y.sum(1, keepdims=True); n_corr = int(suspect.sum())
            # (e) adaptive weights (computed from E of this round, after correction status is known)
            if self.use_reweight:
                clean = ~suspect
                up = (1 + E) ** self.gamma
                if self.cap: up = np.minimum(up, self.w_clip)
                down = conf * np.exp(-E) if self.cap else conf * (1 + E) ** (-self.gamma)   # v2 weight constraint
                w = np.where(clean, up, down)
                w = w / w.mean()
            # (f) error-driven augmentation set
            if self.aug_rule >= 2:
                aug_idx = list(np.where(disagree & ~suspect)[0])
            else:
                aug_idx = list(np.where(disagree & ~suspect)[0]) + list(np.where(E > np.quantile(E, .8))[0])
            aug_idx = sorted(set(aug_idx))
            self.history.append(dict(round=r, oof_err=float(disagree.mean()), n_suspect=int(suspect.sum()),
                                     n_corrected=n_corr, n_aug_src=len(aug_idx), mean_E=float(E.mean()),
                                     n_lowconf=int((disagree & low_conf).sum()), n_star=int((disagree & star_conflict).sum())))
            if self.verbose: print(self.history[-1])
        # final student on all training data with corrected labels, weights and augmentation
        tt, YY, ww = texts, Y, w
        if self.use_aug and aug_idx:
            at, aY, aw = self._augment(texts, Y, w, aug_idx, rng)
            tt, YY, ww = texts + at, np.vstack([Y, aY]), np.concatenate([w, aw])
        self.model = (self.make_final or self.make_student)(); self.model.fit(tt, YY, self._cb(YY, ww))
        self.Y_final, self.w_final, self.suspect, self.E = Y, w, suspect, E
        return self

    def predict_proba(self, texts):
        return self.model.predict_proba(list(texts))
