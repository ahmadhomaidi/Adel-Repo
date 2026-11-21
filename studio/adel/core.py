"""
ADEL-Sent — Adaptive Error-Driven Learning for Robust Indonesian Sentiment Analysis
Core implementation (student-agnostic).

Ide utama:
  Label awal (silver) berasal dari IndoBERT-sentimen (teacher, penelitian sebelumnya).
  Teacher tidak sempurna pada domain ulasan aplikasi (mis. keluhan teknis sering dianggap netral).
  ADEL-Sent melatih student secara iteratif dan memakai *sinyal error* student untuk:
    (1) Adaptive error-memory reweighting  : sampel sulit-tapi-bersih diberi bobot lebih (focal-like, EMA error)
    (2) Noise-aware label correction       : sampel "tersangka salah label" (student tidak setuju + teacher ragu
                                             atau rating bintang bertentangan) dikoreksi secara lunak memakai
                                             gabungan prediksi student & prior rating bintang
    (3) Error-driven augmentation          : sampel yang masih salah diprediksi diperbanyak dengan perturbasi
                                             bahasa informal (slang, typo, singkatan) -> robust terhadap noise teks
    (4) Class-balanced weighting            : mengatasi ketidakseimbangan kelas
Semua hyperparameter ditetapkan a-priori (tidak di-tuning pada label referensi).
v2 (default): small-loss gate, bobot di-clip, augmentasi hanya sampel salah-prediksi yang dipercaya.
"""
import re, random
import numpy as np
from sklearn.model_selection import StratifiedKFold

def pd_isna(x):
    import pandas as pd
    return pd.isna(x)

CLASSES = ['positive', 'neutral', 'negative']
C2I = {c: i for i, c in enumerate(CLASSES)}

# ---------------- prior dari rating bintang (weak second view) ----------------
def star_prior(star):
    if star >= 4:  return np.array([0.70, 0.20, 0.10])
    if star == 3:  return np.array([0.25, 0.50, 0.25])
    return np.array([0.10, 0.30, 0.60])

# ---------------- augmentasi / perturbasi teks informal ----------------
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

# Perturbasi UJI (berbeda dari augmentasi latih: hapus vokal & campuran, untuk menghindari kebocoran)
def perturb_test(text, rng, level=.3):
    ws = text.split(); out = []
    for w in ws:
        r = rng.random()
        if r < level * .4 and len(w) > 3:
            w = w[0] + re.sub('[aiueo]', '', w[1:])                  # "sangat membantu" -> "sngt mmbnt"
        elif r < level * .7 and len(w) > 3:
            i = rng.randrange(1, len(w) - 1); w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        elif r < level:
            w = w.upper() if rng.random() < .5 else w + w[-1] * 3
        out.append(w)
    return ' '.join(out)

# ---------------- ADEL-Sent ----------------
class ADELSent:
    def __init__(self, make_student, rounds=3, inner_folds=4, lam=.5, tau_conf=.90, eta=.6,
                 gamma=1.0, n_aug=2, aug_weight=.5, use_reweight=True, use_correction=True,
                 use_aug=True, use_star=True, use_classbal=True, seed=0, verbose=False,
                 make_final=None, aug_pool=None, version=2, q_gate=.15, w_clip=2.0, callback=None):
        self.__dict__.update(locals()); del self.__dict__['self']

    def _cb(self, Y, w):
        if not self.use_classbal: return w
        mass = (Y * w[:, None]).sum(0) + 1e-6
        cw = mass.sum() / (len(CLASSES) * mass)
        return w * (Y * cw[None, :]).sum(1)

    def _augment(self, texts, Y, w, idx, rng):
        at, aY, aw = [], [], []
        for i in idx:
            for _ in range(self.n_aug):
                a = rng.choice(self.aug_pool[texts[i]]) if self.aug_pool else perturb(texts[i], rng)
                at.append(a); aY.append(Y[i]); aw.append(w[i] * self.aug_weight)
        return at, np.array(aY).reshape(-1, len(CLASSES)), np.array(aw)

    def fit(self, texts, teacher_probs, stars):
        rng = random.Random(self.seed)
        texts = list(texts); n = len(texts)
        Q = np.asarray(teacher_probs, float)
        conf = Q.max(1)
        Y = np.eye(len(CLASSES))[Q.argmax(1)]              # silver hard labels (teacher)
        if stars is None or np.all(pd_isna(stars)):
            self.use_star = False; S = np.full((n, len(CLASSES)), 1 / len(CLASSES))
        else:
            S = np.vstack([star_prior(s) if not pd_isna(s) else np.full(len(CLASSES), 1 / len(CLASSES)) for s in stars])
        star_lab = S.argmax(1)
        star_valid = S.max(1) > (1 / len(CLASSES) + 1e-6)
        w = np.ones(n); E = np.zeros(n)
        self.history = []
        aug_idx = []; suspect = np.zeros(n, bool)
        for r in range(self.rounds):
            # --- out-of-fold student predictions on training data -> error signal
            yhard = Y.argmax(1)
            strat = yhard if np.bincount(yhard, minlength=3).min() >= self.inner_folds else None
            skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed + r)
            P = np.zeros((n, len(CLASSES)))
            for tr, va in skf.split(np.zeros(n), yhard if strat is not None else np.zeros(n)):
                tt, YY, ww = [texts[i] for i in tr], Y[tr], w[tr]
                if self.use_aug and aug_idx:
                    trs = set(tr); ai = [i for i in aug_idx if i in trs]
                    at, aY, aw = self._augment(texts, Y, w, ai, rng)
                    if len(at): tt, YY, ww = tt + at, np.vstack([YY, aY]), np.concatenate([ww, aw])
                m = self.make_student(); m.fit(tt, YY, self._cb(YY, ww))
                P[va] = m.predict_proba([texts[i] for i in va])
            e = -(Y * np.log(P + 1e-9)).sum(1)                  # cross-entropy error per sample
            E = self.lam * E + (1 - self.lam) * e if r else e
            disagree = P.argmax(1) != Y.argmax(1)
            # --- noise suspects
            star_conflict = ((star_lab != Y.argmax(1)) & star_valid) if self.use_star else np.zeros(n, bool)
            suspect = disagree & ((conf < self.tau_conf) | star_conflict)
            if self.version >= 2:
                # v2 small-loss gate: sampel dg error EMA teratas (q_gate) di kelasnya & tidak disetujui student = tersangka noise
                yl = Y.argmax(1); gate = np.zeros(n, bool)
                for c in range(len(CLASSES)):
                    mc = yl == c
                    if mc.sum() > 3: gate[mc] = E[mc] >= np.quantile(E[mc], 1 - self.q_gate)
                suspect = suspect | (disagree & gate)
            n_corr = 0
            if self.use_correction and suspect.any():
                evid = P[suspect] * (S[suspect] if self.use_star else 1.0)
                evid /= evid.sum(1, keepdims=True)
                Y[suspect] = (1 - self.eta) * Y[suspect] + self.eta * evid
                Y /= Y.sum(1, keepdims=True); n_corr = int(suspect.sum())
            # --- adaptive reweighting
            if self.use_reweight:
                hard_clean = ~suspect
                if self.version >= 2:
                    w = np.where(hard_clean, np.minimum((1 + E) ** self.gamma, self.w_clip), conf * np.exp(-E))
                else:
                    w = np.where(hard_clean, (1 + E) ** self.gamma, conf * (1 + E) ** (-self.gamma))
                w = w / w.mean()
            # --- error-driven augmentation pool (still-misclassified, not suspects)
            if self.version >= 2:   # v2: augmentasi hanya sampel salah-prediksi yang dipercaya (bukan outlier loss tinggi)
                aug_idx = list(np.where(disagree & ~suspect)[0])
            else:
                aug_idx = list(np.where(disagree & ~suspect)[0]) + list(np.where(E > np.quantile(E, .8))[0])
            aug_idx = sorted(set(aug_idx))
            self.history.append(dict(round=r, oof_err=float(disagree.mean()), n_suspect=int(suspect.sum()),
                                     n_corrected=n_corr, n_aug_src=len(aug_idx), mean_E=float(E.mean())))
            if self.verbose: print(self.history[-1])
            if self.callback: self.callback(r, self.rounds, self.history[-1])
        # --- final student on all training data
        tt, YY, ww = texts, Y, w
        if self.use_aug and aug_idx:
            at, aY, aw = self._augment(texts, Y, w, aug_idx, rng)
            tt, YY, ww = texts + at, np.vstack([Y, aY]), np.concatenate([w, aw])
        self.model = (self.make_final or self.make_student)(); self.model.fit(tt, YY, self._cb(YY, ww))
        self.Y_final, self.w_final, self.suspect = Y, w, suspect
        return self

    def predict_proba(self, texts):
        return self.model.predict_proba(list(texts))
