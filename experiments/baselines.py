"""Noisy-label baselines run under exactly the same outer splits, students and silver labels as ADEL-Sent.
All methods receive only (texts, teacher probabilities) of the outer training fold.
  * SilverHard        : student trained on hard teacher labels (standard practice)
  * ConfidentLearning : Northcutt et al. (2021) - OOF probs -> cleanlab prune_by_noise_rate -> retrain on kept data
  * CoTeachingLite    : Han et al. (2018) adapted to non-neural students - two peers, each trained on the
                        small-loss subset selected by the other peer's OOF loss, forget-rate ramp over rounds
  * DivideMixLite     : Li et al. (2020) without MixUp - per-peer 2-component GMM on OOF loss (co-divide),
                        label refinement for clean set, sharpened co-guessing for noisy set, peer ensemble
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.mixture import GaussianMixture
from cleanlab.filter import find_label_issues
from cleanlab.count import estimate_joint

K = 3

def class_balanced(make):
    """Wrap a student so that sample weights are rescaled to equal total mass per (soft) class,
    exactly as ADEL-Sent's class-balance step; used for all baselines for a fair comparison."""
    class CB:
        def __init__(self): self.m = make()
        def fit(self, texts, Y, w):
            Y = np.asarray(Y); w = np.asarray(w, float)
            mass = (Y * w[:, None]).sum(0) + 1e-6; cw = mass.sum() / (K * mass)
            self.m.fit(texts, Y, w * (Y * cw[None, :]).sum(1)); return self
        def predict_proba(self, tt): return self.m.predict_proba(tt)
    return CB

def oof_probs(make, texts, Y, w, folds=4, seed=0, subset=None):
    """Out-of-fold probabilities for all samples; inner models are trained only on `subset` (bool mask)."""
    n = len(texts); P = np.zeros((n, K)); y = Y.argmax(1)
    subset = np.ones(n, bool) if subset is None else subset
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(np.zeros(n), y):
        tr = tr[subset[tr]]
        m = make().fit([texts[i] for i in tr], Y[tr], w[tr])
        P[va] = m.predict_proba([texts[i] for i in va])
    return P

class _Base:
    def predict_proba(self, tt):
        ps = [m.predict_proba(list(tt)) for m in self.models]
        return np.mean(ps, 0)

class SilverHard(_Base):
    def __init__(self, make, **kw): self.make = make
    def fit(self, texts, Qm, stars=None):
        Y = np.eye(K)[Qm.argmax(1)]; self.models = [self.make().fit(list(texts), Y, np.ones(len(texts)))]; return self

class ConfidentLearning(_Base):
    def __init__(self, make, seed=0, **kw): self.make, self.seed = make, seed
    def fit(self, texts, Qm, stars=None):
        texts = list(texts); y = Qm.argmax(1); Y = np.eye(K)[y]; w = np.ones(len(texts))
        P = oof_probs(self.make, texts, Y, w, seed=self.seed)
        issues = find_label_issues(y, P, filter_by='prune_by_noise_rate')
        keep = ~issues; self.n_removed = int(issues.sum())
        self.models = [self.make().fit([texts[i] for i in np.where(keep)[0]], Y[keep], w[keep])]
        return self

def _noise_rate(y, P):
    try:
        J = estimate_joint(y, P); return float(np.clip(1 - np.trace(J), 0.0, 0.5))
    except Exception:
        return 0.2

class CoTeachingLite(_Base):
    def __init__(self, make, seed=0, rounds=3, **kw): self.make, self.seed, self.rounds = make, seed, rounds
    def fit(self, texts, Qm, stars=None):
        texts = list(texts); n = len(texts); y = Qm.argmax(1); Y = np.eye(K)[y]; w = np.ones(n)
        P0 = oof_probs(self.make, texts, Y, w, seed=self.seed)
        tau = _noise_rate(y, P0); self.tau = tau
        sel = [np.ones(n, bool), np.ones(n, bool)]           # sel[j] = subset used to train peer j
        for r in range(self.rounds):
            fr = tau * (r + 1) / self.rounds                    # forget-rate ramp (Co-teaching schedule)
            new = []
            for j in (0, 1):                                    # peer j selects small-loss data for peer 1-j
                P = oof_probs(self.make, texts, Y, w, seed=self.seed + 17 * j + 101 * r, subset=sel[j])
                loss = -np.log(P[np.arange(n), y] + 1e-9)
                keep = np.zeros(n, bool)
                for c in range(K):                              # class-wise small-loss selection (imbalance-aware)
                    ic = np.where(y == c)[0]
                    keep[ic[np.argsort(loss[ic])[:max(1, int(round((1 - fr) * len(ic))))]]] = True
                new.append(keep)
            sel = [new[1], new[0]]
        self.models = [self.make().fit([texts[i] for i in np.where(s)[0]], Y[s], w[s]) for s in sel]
        return self

def _sharpen(p, T=.5):
    p = p ** (1 / T); return p / p.sum(1, keepdims=True)

class DivideMixLite(_Base):
    def __init__(self, make, seed=0, rounds=2, lambda_u=1.0, **kw):
        self.make, self.seed, self.rounds, self.lambda_u = make, seed, rounds, lambda_u
    def fit(self, texts, Qm, stars=None):
        texts = list(texts); n = len(texts); y = Qm.argmax(1); Y0 = np.eye(K)[y]; w = np.ones(n)
        targets = [Y0.copy(), Y0.copy()]; weights = [w.copy(), w.copy()]
        for r in range(self.rounds):
            Ps = [oof_probs(self.make, texts, targets[j], weights[j], seed=self.seed + 31 * j + 7 * r) for j in (0, 1)]
            clean_p = []
            for j in (0, 1):
                loss = -np.log(Ps[j][np.arange(n), y] + 1e-9)
                loss = (loss - loss.min()) / (loss.max() - loss.min() + 1e-12)
                g = GaussianMixture(2, max_iter=50, reg_covar=5e-4, tol=1e-2, random_state=self.seed).fit(loss[:, None])
                clean_p.append(g.predict_proba(loss[:, None])[:, g.means_.argmin()])
            guess = _sharpen((Ps[0] + Ps[1]) / 2)
            for j in (0, 1):                                    # co-divide: peer j uses the other peer's split
                wc = clean_p[1 - j]; lab = wc > .5
                T = np.where(lab[:, None], wc[:, None] * Y0 + (1 - wc[:, None]) * Ps[j], guess)
                targets[j] = T / T.sum(1, keepdims=True)
                weights[j] = np.where(lab, 1.0, self.lambda_u)
        self.models = [self.make().fit(texts, targets[j], weights[j]) for j in (0, 1)]
        self.n_noisy = int((clean_p[0] <= .5).sum())
        return self

class GoldOracle(_Base):
    """Upper bound: the same student trained on human gold labels of the outer training fold."""
    def __init__(self, make, **kw): self.make = make
    def fit(self, texts, gold_labels):
        Y = np.eye(K)[gold_labels]; self.models = [self.make().fit(list(texts), Y, np.ones(len(texts)))]; return self
