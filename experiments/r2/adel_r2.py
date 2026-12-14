"""R2 extension of ADEL-Sent (adel_core.ADELSent) used ONLY for the follow-up analyses of revision 2.
The frozen protocol (adel_core.py) is not modified. This subclass re-implements fit() line-for-line and adds:
  * trace:     per-round record of OOF probabilities, evidence flags and suspects (for the label-change audit);
  * mitigate:  a gold-free rule applied after the loop that reverts a class change back to the teacher label
               when the rule is not satisfied ('margin:<d>', 'double', 'persist', 'starmatch');
  * tech:      optional technical-complaint signal (follow-up study, Reviewer A7): a boolean vector `tech_flag`
               marking teacher-neutral reviews with a technical keyword AND a problem cue; such reviews are
               treated as suspects with the low-rating prior regardless of student disagreement.
With mitigate=None and tech_flag=None the output is identical to adel_core.ADELSent (checked by r2_check_equiv.py).
No gold label is ever passed to this class.
"""
import os, sys, random, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.model_selection import StratifiedKFold
from adel_core import ADELSent, empirical_table, star_prior, star_label, K

TECH = r'login|log in|masuk|daftar|regist|verifik|kode|otp|nomor|nomer|no hp|password|pasword|sandi|akun|error|eror|gagal'
PROB = (r'(tidak|tdk|gak|ga|gk|nggak|ngga|belum|blm|blom|kok|ko) ?(bisa|bs|bsa|muncul|masuk|ada|terdaftar)'
        r'|gagal|error|eror|susah|lemot|keluar sendiri')
def tech_flags(texts):
    t = [x.lower() for x in texts]
    return np.array([bool(re.search(TECH, x)) and bool(re.search(PROB, x)) for x in t])

class ADELSentR2(ADELSent):
    def __init__(self, *a, mitigate=None, tech_flag=None, **kw):
        super().__init__(*a, **kw); self.mitigate = mitigate; self.tech_flag = tech_flag

    def fit(self, texts, teacher_probs, stars):
        rng = random.Random(self.seed)
        texts = list(texts); n = len(texts)
        Q = np.asarray(teacher_probs, float); conf = Q.max(1); t0 = Q.argmax(1)
        Y = np.eye(K)[t0]
        table = empirical_table(stars, t0) if self.prior == 'empirical' else None
        S = np.vstack([star_prior(s, self.prior, table) for s in stars])
        star_lab = np.array([star_label(s) for s in stars])
        tech = np.zeros(n, bool) if self.tech_flag is None else (np.asarray(self.tech_flag, bool) & (t0 == 1))
        PI_NEG = np.array([.10, .30, .60])
        w = np.ones(n); E = np.zeros(n)
        self.history, self.oof, self.trace = [], [], []
        aug_idx = []; suspect = np.zeros(n, bool)
        for r in range(self.rounds):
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
            e = -(Y * np.log(P + 1e-9)).sum(1)
            E = self.lam * E + (1 - self.lam) * e if r else e
            disagree = P.argmax(1) != Y.argmax(1)
            low_conf = (conf < self.tau_conf) if self.use_conf else np.zeros(n, bool)
            star_conflict = (star_lab != Y.argmax(1)) if self.use_star else np.zeros(n, bool)
            evidence = low_conf | star_conflict
            g = np.zeros(n, bool)
            if self.gate:
                yl = Y.argmax(1)
                for c in range(K):
                    mc = yl == c
                    if mc.sum() > 3: g[mc] = E[mc] >= np.quantile(E[mc], 1 - self.q_gate)
                evidence = evidence | g
            suspect = disagree & evidence
            tsus = tech & (Y.argmax(1) == 1)            # follow-up only: technical-complaint signal
            suspect_all = suspect | tsus
            self.trace.append(dict(P=P.copy(), label_before=Y.argmax(1).copy(), disagree=disagree, low_conf=low_conf,
                                   star_conflict=star_conflict, gate=g, suspect=suspect_all.copy()))
            n_corr = 0
            if self.use_correction and suspect_all.any():
                Sx = S.copy(); Sx[tsus] = PI_NEG
                evid = P[suspect_all] * (Sx[suspect_all] if self.use_star else 1.0)
                if not self.use_star: evid = evid * np.where(tsus[suspect_all, None], PI_NEG, 1.0)
                evid /= evid.sum(1, keepdims=True)
                Y[suspect_all] = (1 - self.eta) * Y[suspect_all] + self.eta * evid
                Y /= Y.sum(1, keepdims=True); n_corr = int(suspect_all.sum())
            suspect = suspect_all
            if self.use_reweight:
                clean = ~suspect
                up = (1 + E) ** self.gamma
                if self.cap: up = np.minimum(up, self.w_clip)
                down = conf * np.exp(-E) if self.cap else conf * (1 + E) ** (-self.gamma)
                w = np.where(clean, up, down); w = w / w.mean()
            if self.aug_rule >= 2:
                aug_idx = list(np.where(disagree & ~suspect)[0])
            else:
                aug_idx = list(np.where(disagree & ~suspect)[0]) + list(np.where(E > np.quantile(E, .8))[0])
            aug_idx = sorted(set(aug_idx))
            self.history.append(dict(round=r, oof_err=float(disagree.mean()), n_suspect=int(suspect.sum()), n_corrected=n_corr))
        # ---- gold-free mitigation of class changes (R2) ----
        self.reverted = np.zeros(n, bool)
        if self.mitigate:
            keep = self.keep_mask(t0, Y.argmax(1), conf, star_lab)
            rev = (Y.argmax(1) != t0) & ~keep
            Y[rev] = np.eye(K)[t0[rev]]; self.reverted = rev
        tt, YY, ww = texts, Y, w
        if self.use_aug and aug_idx:
            at, aY, aw = self._augment(texts, Y, w, aug_idx, rng)
            tt, YY, ww = texts + at, np.vstack([Y, aY]), np.concatenate([w, aw])
        self.model = (self.make_final or self.make_student)(); self.model.fit(tt, YY, self._cb(YY, ww))
        self.Y_final, self.w_final, self.suspect, self.E = Y, w, suspect, E
        return self

    def keep_mask(self, t0, yl, conf, star_lab):
        """True = keep the change. Each rule uses only training-fold quantities (no gold)."""
        Pf = self.trace[-1]['P']; n = len(t0); rule = self.mitigate
        if rule.startswith('margin:'):
            d = float(rule.split(':')[1]); return Pf[np.arange(n), yl] - Pf[np.arange(n), t0] >= d
        if rule == 'double':            # >= 2 independent evidence sources in the round the change first appeared
            ev = np.zeros(n, int); seen = np.zeros(n, bool)
            for tr in self.trace:
                first = tr['suspect'] & ~seen
                ev[first] = (tr['low_conf'].astype(int) + tr['star_conflict'] + tr['gate'])[first]; seen |= tr['suspect']
            return ev >= 2
        if rule == 'persist':           # the student disagreed with the teacher label in every round
            return np.all([tr['P'].argmax(1) != t0 for tr in self.trace], axis=0)
        if rule == 'starmatch':         # new class equals the rating-implied class
            return yl == star_lab
        raise ValueError(rule)
