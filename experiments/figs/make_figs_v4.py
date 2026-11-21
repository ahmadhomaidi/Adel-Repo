import os
"""All article figures (English text), revision R1."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from style import *
from matplotlib.patches import FancyBboxPatch
import data as Dt
from prep import normalize
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'res') + '/'
d = Dt.d
CLS = {'positive': BLUE, 'neutral': GRAY, 'negative': ORANGE}
ORD = ['positive', 'neutral', 'negative']; EN = {'positive': 'Positive', 'neutral': 'Neutral', 'negative': 'Negative'}
from sklearn.metrics import cohen_kappa_score
which = sys.argv[1:] or ['1', '3', '4', '5', '6', '7', '8', '9', '10']

# ------------------------------------------------------------------ Fig 1 framework
if '1' in which:
    fig, ax = plt.subplots(figsize=(7.1, 3.2)); ax.set_xlim(-1, 107); ax.set_ylim(0, 46); ax.axis('off')
    def box(x, y, w, h, txt, fc='#ffffff', ec='#52514e', fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.0', fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)
    def arr(x1, y1, x2, y2, c='#52514e'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.1, shrinkA=0, shrinkB=0))
    box(0, 32, 16, 10, 'Google Play\nreviews\n(training fold)')
    box(20, 32, 16, 10, 'Preprocessing\n& slang\nnormalization')
    box(40, 32, 17, 10, 'IndoBERT teacher\n(SmSA): silver label\n$\\hat{y}_i$, confidence $c_i$', fc=LIGHTBLUE, ec=BLUE)
    box(0, 16, 16, 9, 'Star rating\n(weak prior $\\pi_i$)')
    arr(16, 37, 20, 37); arr(36, 37, 40, 37)
    ax.add_patch(FancyBboxPatch((60, 2), 40, 42, boxstyle='round,pad=0.3,rounding_size=1.5', fc='#f6f6f4', ec=GRAY, lw=.8, ls='--'))
    ax.text(80, 42, 'ADEL-Sent loop (R rounds)', ha='center', fontsize=8, fontweight='bold')
    Y = [32, 23, 14, 5]
    T = ['1. Out-of-fold student prediction\n→ error $e_i$ and EMA memory $E_i$', '2. Noise-suspect detection (confidence,\nstar conflict, small-loss gate)',
         '3. Soft label correction\n+ adaptive reweighting $w_i$', '4. Error-driven augmentation\n(slang, typos, elongation)']
    for y, t in zip(Y, T): box(62, y, 34, 7, t)
    for a, b in zip(Y[:-1], Y[1:]): arr(79, a, 79, b + 7)
    arr(57, 37, 62, 35.5)
    ax.annotate('', xy=(96.3, 35.5), xytext=(96.3, 8.5), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.1, connectionstyle='arc3,rad=0.45'))
    ax.text(104.5, 22, 'next round', fontsize=7, color=BLUE, ha='center', va='center', rotation=90)
    arr(16, 20.5, 62, 26.5)
    ax.text(36, 25.4, 'second evidence for correction', fontsize=7, color='#52514e', ha='center', rotation=7)
    box(8, 3, 46, 8, 'Final student (TF-IDF / Embedding / Hybrid / IndoBERT-FT)\ntrained with corrected labels $\\tilde{y}_i$ and weights $w_i$', fc=LIGHTBLUE, ec=BLUE)
    arr(62, 8.5, 54, 7)
    save(fig, 'fig1_framework.png')

# ------------------------------------------------------------------ Fig 3 data & preprocessing
if '3' in which:
    fig = plt.figure(figsize=(7.1, 2.35)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 2.1], wspace=.38)
    ax = fig.add_subplot(gs[0]); vc = d.star.value_counts().sort_index()
    b = ax.bar(vc.index, vc.values, color=BLUE, width=.62); ax.bar_label(b, fontsize=7, padding=1, color='#52514e')
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel('Star rating'); ax.set_ylabel('Reviews'); ax.set_title('(a) Rating distribution'); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
    ax = fig.add_subplot(gs[1]); wl = d.text.str.split().str.len()
    ax.hist(wl.clip(upper=60), bins=np.arange(0, 64, 4), color=BLUE, edgecolor='white', lw=.8)
    ax.axvline(wl.median(), color=ORANGE, lw=1.2, ls=(0, (4, 3))); ax.text(wl.median() + 1.5, ax.get_ylim()[1] * .88, f'median = {int(wl.median())}', color='#52514e', fontsize=7)
    ax.set_xlabel('Words per review (clipped at 60)'); ax.set_ylabel('Reviews'); ax.set_title('(b) Review length'); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
    ax = fig.add_subplot(gs[2]); ax.axis('off'); ax.set_title('(c) Preprocessing examples (raw → normalized)')
    ex = ['Kok gk bisa login, padahal udh diubah passwordnya,', 'Mantap.....memudahkan pembayaran UTAP ...👍👍', 'Sangat membantu utk anak2 kami']
    y = .9
    for t in ex:
        n = normalize(t)
        ax.text(0, y, 'raw', fontsize=6.5, color=GRAY, va='top', transform=ax.transAxes)
        ax.text(.13, y, t.replace('👍👍', '[thumbs-up x2]'), fontsize=7, va='top', transform=ax.transAxes, color=INK)
        ax.text(0, y - .13, 'norm.', fontsize=6.5, color=BLUE, va='top', transform=ax.transAxes)
        ax.text(.13, y - .13, n, fontsize=7, va='top', transform=ax.transAxes, color=BLUE)
        y -= .32
    save(fig, 'fig3_data.png')

# ------------------------------------------------------------------ Fig 4 teacher labelling
if '4' in which:
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.05), gridspec_kw=dict(wspace=.45))
    ax = axs[0]; src = [('Gold', d.label_gold, INK), ('Teacher', d.label_indobert, BLUE), ('Stars', d.label_star, GRAY)]
    x = np.arange(3); w = .26
    for j, (n, s, c) in enumerate(src):
        v = [int((s == k).sum()) for k in ORD]; ax.bar(x + (j - 1) * w, v, w * .92, color=c, label=n)
    ax.set_xticks(x); ax.set_xticklabels([EN[k] for k in ORD], fontsize=7); ax.set_ylabel('Reviews'); ax.set_title('(a) Label distribution')
    ax.legend(frameon=False, fontsize=6.5, loc='upper right', handlelength=1); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
    ax = axs[1]; ok = d.label_indobert == d.label_gold; bins = np.linspace(.4, 1, 13)
    ax.hist([d.conf_indobert[ok], d.conf_indobert[~ok]], bins=bins, stacked=True, color=[BLUE, ORANGE], edgecolor='white', lw=.6, label=['Correct', 'Wrong'])
    ax.set_xlabel('Teacher confidence'); ax.set_title('(b) Confidence vs. gold'); ax.legend(frameon=False, fontsize=6.5, loc='upper left', handlelength=1)
    ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
    save(fig, 'fig4_teacher.png')

# ------------------------------------------------------------------ Fig 5 confusion matrices
def heat(ax, M, rl, cl, title, xl, yl, cmap=SEQ, fmt='{:d}'):
    ax.imshow(M, cmap=cmap, vmin=0, vmax=M.max())
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha='center', va='center', fontsize=7.5, color='white' if M[i, j] > M.max() * .55 else INK)
    ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0])); ax.set_xticklabels(cl, fontsize=7); ax.set_yticklabels(rl, fontsize=7)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
lab = ['Pos', 'Neu', 'Neg']
if '5' in which:
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.95), gridspec_kw=dict(wspace=.55))
    k1 = cohen_kappa_score(d.gold_a1, d.gold_a2); k2 = cohen_kappa_score(d.label_gold, d.label_indobert)
    heat(axs[0], pd.crosstab(d.gold_a1, d.gold_a2).reindex(index=ORD, columns=ORD).values, lab, lab, f'(a) Annotators (κ = {k1:.3f})', 'Annotator 2', 'Annotator 1')
    heat(axs[1], pd.crosstab(d.label_gold, d.label_indobert).reindex(index=ORD, columns=ORD).values, lab, lab, f'(b) Teacher (κ = {k2:.3f})', 'IndoBERT teacher', 'Gold label')
    save(fig, 'fig5_confusion.png')

# ------------------------------------------------------------------ Fig 6 ADEL dynamics + refinement (transductive, gold-free)
if '6' in which:
    H = pd.read_csv(RES + 'refine_full_history.csv'); RF = pd.read_csv(RES + 'refine_full.csv')
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.05), gridspec_kw=dict(wspace=.5))
    ax = axs[0]
    for ver, c, mk in [('ADEL-Sent v1', AQUA, 's'), ('ADEL-Sent v2', BLUE, 'D')]:
        gg = H[H.method == ver].groupby('round').n_suspect.agg(['mean', 'std']).reset_index()
        ax.errorbar(gg['round'] + 1 + (.08 if 'v2' in ver else -.08), gg['mean'], yerr=gg['std'], color=c, marker=mk, ms=4, lw=1.5, capsize=2, elinewidth=.8, label=ver)
    ax.set_xticks([1, 2, 3]); ax.set_xlabel('Round'); ax.set_ylabel('Noise suspects'); ax.set_title('(a) Suspects per round')
    ax.legend(frameon=False, fontsize=6.5, handlelength=1.4); ax.grid(axis='y', **GRID); ax.set_ylim(0)
    ax = axs[1]; gg = RF[RF.method.isin(['ADEL-Sent v1', 'ADEL-Sent v2'])].groupby('method')[['fixed', 'broken']].mean(); x = np.arange(2)
    b1 = ax.bar(x - .19, gg.fixed, .36, color=BLUE, label='Fixed'); b2 = ax.bar(x + .19, gg.broken, .36, color=ORANGE, label='Broken')
    ax.bar_label(b1, fmt='%.1f', fontsize=7, padding=1); ax.bar_label(b2, fmt='%.1f', fontsize=7, padding=1)
    ax.set_xticks(x); ax.set_xticklabels(['v1', 'v2']); ax.set_ylabel('Labels (mean of 5 seeds)'); ax.set_title('(b) Label changes vs. gold')
    ax.legend(frameon=False, fontsize=6.5, handlelength=1, loc='upper center', ncol=2, columnspacing=1); ax.grid(axis='y', **GRID); ax.set_axisbelow(True); ax.set_ylim(0, gg.values.max() * 1.35)
    save(fig, 'fig6_adel.png')

# ------------------------------------------------------------------ Fig 7 main results with 95% CI
SM = pd.read_csv(RES + 'summary_main.csv') if '7' in which or '8' in which else None
MS = [('Silver-hard', ORANGE, 'o', 'Silver-hard'), ('CL', AQUA, 's', 'Confident learning'), ('Co-teaching', PURPLE, '^', 'Co-teaching'),
      ('DivideMix-lite', OLIVE, 'v', 'DivideMix-lite'), ('ADEL-Sent v2', BLUE, 'D', 'ADEL-Sent v2')]
CONDS = ['none', 'U10', 'U20', 'U30', 'N2U40', 'U2N40', 'FD20']
CL_ = ['Natural', 'U10', 'U20', 'U30', 'Neg→Neu', 'Neu→Neg', 'Feat.-dep.']
if '7' in which:
    studs = [s for s in ['tfidf', 'emb', 'hybrid'] if (SM.student == s).any()]
    title = {'tfidf': 'TF-IDF + LR', 'emb': 'IndoBERT embedding + LR', 'hybrid': 'Hybrid (TF-IDF + embedding)'}
    fig, axs = plt.subplots(len(studs), 1, figsize=(7.1, 2.0 * len(studs) + .3), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, st in zip(axs, studs):
        g = SM[SM.student == st]
        gold = g[(g.model == 'Gold-trained (upper bound)')]['mean'].mean(); teach = g[(g.model == 'Teacher (zero-shot)')]['mean'].mean()
        ax.axhline(gold, color=INK, lw=.9, ls=(0, (1, 1.5)), label='Gold-trained upper bound')
        ax.axhline(teach, color=GRAY, lw=.9, ls=(0, (4, 3)), label='Teacher zero-shot')
        for j, (m, c, mk, lb) in enumerate(MS):
            v = g[g.model == m].set_index('cond').reindex(CONDS)
            x = np.arange(len(CONDS)) + (j - 2) * .14
            ax.errorbar(x, v['mean'], yerr=[v['mean'] - v.ci_lo, v.ci_hi - v['mean']], fmt=mk, color=c, ms=3.8, elinewidth=.8, capsize=0, label=lb)
        ax.set_title(title[st], loc='left'); ax.set_ylabel('Macro-F1'); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
        ax.axvline(.5, color='#d0cfca', lw=.7); ax.axvline(3.5, color='#d0cfca', lw=.7); ax.axvline(5.5, color='#d0cfca', lw=.7)
    axs[-1].set_xticks(range(len(CONDS))); axs[-1].set_xticklabels(CL_)
    axs[-1].set_xlabel('Training-label condition (natural teacher noise, uniform 10–30%, class-dependent 40%, feature-dependent 20%)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, 'fig7_main.png')

# ------------------------------------------------------------------ Fig 8 robustness to informal-text perturbations
if '8' in which:
    M = pd.read_csv(RES + 'main_all_none.csv')
    studs = [s for s in ['emb', 'hybrid', 'tfidf'] if (M.student == s).any()]
    SPL = ['typo', 'emoji', 'codemix', 'regional']; SPN = ['Typo', 'Emoji', 'Code-mixing', 'Regional']
    MM = [('Teacher (zero-shot)', GRAY, 'Teacher zero-shot'), ('Silver-hard', ORANGE, 'Silver-hard'), ('CL', AQUA, 'CL'), ('ADEL-Sent v2', BLUE, 'ADEL-Sent v2'), ('Gold-trained (upper bound)', INK, 'Gold-trained')]
    fig, axs = plt.subplots(1, len(studs), figsize=(7.1, 2.3), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, st in zip(axs, studs):
        g = M[M.student == st]
        for j, (m, c, lb) in enumerate(MM):
            if m == 'Teacher (zero-shot)':
                AG = json.load(open(RES + 'aug_analysis.json')); v = [AG[f'teacher_f1_{s}'] - AG['teacher_f1_clean'] for s in SPL]
            else:
                gg = g[g.model == m].groupby('split').f1.mean()
                if gg.empty: continue
                v = [gg.get(s, np.nan) - gg['clean'] for s in SPL]
            ax.bar(np.arange(4) + (j - 2) * .16, v, .15, color=c, label=lb)
        ax.axhline(0, color='#52514e', lw=.7); ax.set_xticks(range(4)); ax.set_xticklabels(SPN, fontsize=7)
        ax.set_title({'emb': 'IndoBERT embedding + LR', 'hybrid': 'Hybrid', 'tfidf': 'TF-IDF + LR'}[st]); ax.grid(axis='y', **GRID); ax.set_axisbelow(True)
    axs[0].set_ylabel('Δ macro-F1 (perturbed − clean)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .9)); save(fig, 'fig8_robust.png')

# ------------------------------------------------------------------ Fig 9 ablation heatmap
if '9' in which:
    DL = pd.read_csv(RES + 'ablate_deltas.csv')
    rows = ['v2 - class balance', 'v2 - label correction', 'v2 - reweighting', 'v2 - augmentation', 'v2 - rating information', 'v2 - confidence trigger',
            'v2 - small-loss gate', 'v2 - weight constraint', 'v2 - v2 aug. rule', 'v1', 'v1 + small-loss gate', 'v1 + weight constraint', 'v1 + v2 aug. rule']
    RN = ['− class balance', '− label correction', '− reweighting', '− augmentation', '− rating information', '− confidence trigger',
          '− small-loss gate', '− weight constraint', '− v2 aug. rule', 'v1 (no v2 parts)', 'v1 + small-loss gate', 'v1 + weight constraint', 'v1 + v2 aug. rule']
    cols = [(s, c) for s in ['tfidf', 'emb', 'hybrid'] for c in ['none', 'U20', 'N2U40'] if ((DL.student == s) & (DL.cond == c) & DL.config.isin(rows)).any()]
    Mx = np.full((len(rows), len(cols)), np.nan); Sig = np.zeros_like(Mx, bool)
    for j, (s, c) in enumerate(cols):
        for i, r in enumerate(rows):
            q = DL[(DL.student == s) & (DL.cond == c) & (DL.config == r)]
            if len(q): Mx[i, j] = q['diff'].iloc[0]; Sig[i, j] = (q.lo.iloc[0] > 0) or (q.hi.iloc[0] < 0)
    fig, ax = plt.subplots(figsize=(7.1, 3.6))
    lim = np.nanmax(np.abs(Mx)); ax.imshow(Mx, cmap=DIV, vmin=-lim, vmax=lim, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(Mx[i, j]): ax.text(j, i, f'{Mx[i, j]:+.3f}' + ('*' if Sig[i, j] else ''), ha='center', va='center', fontsize=6.6, fontweight='bold' if Sig[i, j] else 'normal')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(RN, fontsize=7.2)
    SN = {'tfidf': 'TF-IDF', 'emb': 'Embedding', 'hybrid': 'Hybrid'}; CN = {'none': 'natural', 'U20': 'U20', 'N2U40': 'Neg→Neu'}
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f'{SN[s]}\n{CN[c]}' for s, c in cols], fontsize=7)
    ax.axhline(8.5, color=INK, lw=.8)
    for j in range(1, len(cols)):
        if cols[j][0] != cols[j - 1][0]: ax.axvline(j - .5, color=INK, lw=.8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.set_title('Δ macro-F1 relative to full ADEL-Sent v2 (negative = component helps); * 95% corrected CI excludes 0', fontsize=8)
    save(fig, 'fig9_ablation.png')

# ------------------------------------------------------------------ Fig 10 prior + hyper-parameter sensitivity
if '10' in which:
    SA = pd.read_csv(RES + 'summary_ablate.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=.32))
    ax = axs[0]
    PR = ['prior=default', 'prior=weak', 'prior=strong', 'prior=uniform', 'prior=empirical', 'prior=none (no rating)']
    PN = ['Default', 'Weak', 'Strong', 'Uniform', 'Empirical', 'No rating']
    combos = [(s, c) for s in ['emb', 'hybrid'] for c in ['none', 'U20', 'N2U40'] if ((SA.student == s) & (SA.cond == c) & SA.config.isin(PR)).any()]
    cols_ = [BLUE, AQUA, PURPLE, ORANGE, OLIVE, GRAY]
    for j, (s, c) in enumerate(combos):
        g = SA[(SA.student == s) & (SA.cond == c)].set_index('config')
        base = g.loc['prior=default', 'f1']
        ax.plot(range(len(PR)), [g.loc[p, 'f1'] - base if p in g.index else np.nan for p in PR], marker='o', ms=3.5, lw=1.1, color=cols_[j % 6],
                ls='-' if s == 'emb' else '--', label=f'{"Emb" if s == "emb" else "Hybrid"} · {dict(none="natural", U20="U20", N2U40="Neg→Neu")[c]}')
    ax.axhline(0, color='#52514e', lw=.7); ax.set_xticks(range(len(PR))); ax.set_xticklabels(PN, rotation=30, ha='right', fontsize=7)
    ax.set_ylabel('Δ macro-F1 vs. default prior'); ax.set_title('(a) Rating-prior sensitivity'); ax.grid(axis='y', **GRID)
    ax.legend(frameon=False, fontsize=6, ncol=1, loc='lower left')
    ax = axs[1]
    P = [('tau_conf', 'τ', [.80, .95], .90), ('eta', 'η', [.3, .9], .6), ('q_gate', 'q', [.05, .30], .15), ('rounds', 'R', [1, 5], 3), ('lam', 'λ', [.2, .8], .5),
         ('w_clip', 'w_max', [1.5, 3.0], 2.0), ('inner_folds', 'K', [3, 5], 4), ('n_aug', 'n_aug', [1, 4], 2)]
    g = SA[(SA.student == 'emb')]
    lbls = []; xs = 0
    for k, sym, vals, dflt in P:
        for cnd, c, off in [('none', BLUE, -.18), ('U20', ORANGE, .18)]:
            gg = g[g.cond == cnd].set_index('config')
            if 'default (v2)' not in gg.index: continue
            base = gg.loc['default (v2)', 'f1']; based = gg.loc['default (v2)', 'f1_dev']
            for v, mk in zip(vals, ['v', '^']):
                key = f'{k}={v}'
                if key in gg.index:
                    ax.plot(xs + off, gg.loc[key, 'f1'] - base, marker=mk, color=c, ms=4.5, ls='none')
                    ax.plot(xs + off, gg.loc[key, 'f1_dev'] - based, marker=mk, mfc='none', mec=c, ms=4.5, ls='none')
        lbls.append(f'{sym}\n{vals[0]}/{vals[1]}'); xs += 1
    ax.axhline(0, color='#52514e', lw=.7); ax.set_xticks(range(len(lbls))); ax.set_xticklabels(lbls, fontsize=6.8)
    ax.set_ylabel('Δ macro-F1 vs. default'); ax.set_title('(b) Hyper-parameter sensitivity (embedding student)'); ax.grid(axis='y', **GRID)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, marker='o', ls='none', ms=4, label='natural noise'), Line2D([], [], color=ORANGE, marker='o', ls='none', ms=4, label='U20'),
          Line2D([], [], color='#52514e', marker='v', ls='none', ms=4, label='lower value'), Line2D([], [], color='#52514e', marker='^', ls='none', ms=4, label='higher value'),
          Line2D([], [], color='#52514e', marker='o', ls='none', ms=4, label='filled: gold F1'), Line2D([], [], mec='#52514e', mfc='none', marker='o', ls='none', ms=4, label='open: gold-free dev F1')]
    ax.legend(handles=hs, frameon=False, fontsize=6, ncol=3, loc='lower center', bbox_to_anchor=(.5, -.42))
    save(fig, 'fig10_sensitivity.png')
print('figs ok', which)
