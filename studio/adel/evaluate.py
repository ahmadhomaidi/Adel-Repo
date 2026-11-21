"""Evaluasi: cross-validation baseline vs ADEL-Sent, injeksi noise label, dan uji perturbasi teks."""
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from .core import ADELSent, perturb_test

C2I = {'positive': 0, 'neutral': 1, 'negative': 2}
LANG = 'id'
_TXT = {'id': dict(orig='asli', pert='terperturbasi', ref='referensi', prog='Ulangan {r}, fold {k}, noise {n}%: {m}'),
        'en': dict(orig='original', pert='perturbed', ref='reference', prog='Repeat {r}, fold {k}, noise {n}%: {m}')}


def flip_noise(Q, rate, rng):
    """Injeksi label-noise sintetis: sebagian label silver diganti acak (teacher 'yakin' pada label salah)."""
    Qn = Q.copy()
    idx = rng.choice(len(Qn), int(rate * len(Qn)), replace=False)
    for i in idx:
        cur = Qn[i].argmax(); new = rng.choice([c for c in range(3) if c != cur])
        Qn[i] = np.eye(3)[new] * .9 + .05
    return Qn


def run_cv(texts, Q, stars, make_student, ref=None, noise_levels=(0.0,), n_folds=5, repeats=1,
           test_perturb=True, adel_kwargs=None, aug_pool=None, progress=None):
    """
    ref: array label referensi (0/1/2) atau -1 bila tidak ada. Bila tidak ada label referensi sama sekali,
         evaluasi memakai label silver teacher sebagai target uji (protokol 'silver-recovery').
    Data latih selalu memakai label silver (+ noise sintetis); data uji = baris yang punya target.
    """
    adel_kwargs = adel_kwargs or {}
    n = len(texts)
    ysil = Q.argmax(1)
    if ref is not None and (ref >= 0).sum() >= n_folds * 3:
        target, protocol = ref, _TXT[LANG]['ref']
    else:
        target, protocol = ysil, 'silver-recovery'
    has_t = np.where(target >= 0)[0]
    total = repeats * n_folds * len(noise_levels) * 2
    done = 0
    rows = []
    L = _TXT[LANG]
    for rep in range(repeats):
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=100 + rep)
        for k, (_, te_rel) in enumerate(skf.split(has_t, target[has_t])):
            te = has_t[te_rel]
            tr = np.setdiff1d(np.arange(n), te)
            yt = target[te]
            te_txt = [texts[i] for i in te]
            rng_te = random.Random(7 + 1000 * rep + k)
            splits = [(L['orig'], te_txt)]
            if test_perturb:
                splits.append((L['pert'], [perturb_test(t, rng_te) for t in te_txt]))
            if protocol == L['ref']:
                p = ysil[te]
                rows.append(dict(model='Teacher IndoBERT', noise=0.0, rep=rep, fold=k, split=L['orig'],
                                 f1=f1_score(yt, p, average='macro'), acc=accuracy_score(yt, p)))
            for nz in noise_levels:
                Qtr = flip_noise(Q[tr], nz, np.random.default_rng(1000 * rep + k)) if nz else Q[tr]
                st = None if stars is None else stars[tr]
                for name in ['Baseline (silver-hard)', 'ADEL-Sent']:
                    if name == 'ADEL-Sent':
                        m = ADELSent(make_student, seed=k, aug_pool=aug_pool, **adel_kwargs)
                    else:
                        m = ADELSent(make_student, rounds=0, use_aug=False, use_classbal=False, seed=k)
                    m.fit([texts[i] for i in tr], Qtr, st)
                    for sp, tt in splits:
                        p = m.predict_proba(tt).argmax(1)
                        rows.append(dict(model=name, noise=nz, rep=rep, fold=k, split=sp,
                                         f1=f1_score(yt, p, average='macro'), acc=accuracy_score(yt, p)))
                    done += 1
                    if progress: progress(done / total, L['prog'].format(r=rep + 1, k=k + 1, n=int(nz * 100), m=name))
    return pd.DataFrame(rows), protocol


def paired_test(R, n_folds=5):
    """ADEL-Sent vs baseline, paired per outer fold, separately for each noise level (clean test text).
    Corrected resampled t-test (Nadeau & Bengio 2003): variance x (1/J + n_test/n_train); 95% CI and Cohen d_z.
    Returns the result for the lowest noise level plus a per-noise list (key 'by_noise')."""
    import numpy as np
    from scipy import stats
    P = R[R.model.isin(['Baseline (silver-hard)', 'ADEL-Sent']) & (R.split == 'clean')].pivot_table(
        index=['noise', 'rep', 'fold'], columns='model', values='f1').dropna()
    if len(P) < 3:
        return None
    ratio = 1.0 / (n_folds - 1); out = []
    for nz, g in P.groupby(level='noise'):
        d = (g['ADEL-Sent'] - g['Baseline (silver-hard)']).values; J = len(d); m = d.mean(); v = d.var(ddof=1) if J > 1 else 0.0
        if J < 2 or v == 0:
            p, lo, hi = (1.0 if m == 0 else 0.0), m, m
        else:
            se = np.sqrt((1 / J + ratio) * v); tc = stats.t.ppf(.975, J - 1)
            p = float(2 * stats.t.sf(abs(m / se), J - 1)); lo, hi = m - tc * se, m + tc * se
        out.append(dict(noise=float(nz), n=J, mean_delta=float(m), ci_lo=float(lo), ci_hi=float(hi), wins=int((d > 0).sum()),
                        dz=float(m / np.sqrt(v)) if v > 0 else 0.0, p=float(p)))
    res = dict(out[0]); res['by_noise'] = out
    return res
