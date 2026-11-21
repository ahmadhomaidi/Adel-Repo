"""Fig. 2 (new): nested evaluation protocol and the exact points where gold labels are accessed."""
from style import *
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(7.1, 3.55)); ax.set_xlim(0, 110); ax.set_ylim(0, 56); ax.axis('off')
def box(x, y, w, h, txt, fc='#ffffff', ec='#52514e', fs=6.8, lw=1, ls='-', bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')
def arr(x1, y1, x2, y2, c='#52514e', ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))
GOLD = '#c9542a'
# stage 0: development (no gold)
ax.add_patch(FancyBboxPatch((0.5, 38), 30, 16.5, boxstyle='round,pad=0.3,rounding_size=1', fc='#f6f6f4', ec=GRAY, lw=.8, ls='--'))
ax.text(15.5, 52.6, 'Stage 0 - design (no gold labels)', ha='center', fontsize=7.2, fontweight='bold')
box(2, 39.5, 27, 11, 'Silver-recovery dev protocol:\nnoise injected into teacher labels;\nscore = recovery of clean teacher\nlabels → v2 design and all\nhyper-parameters fixed a priori', fs=5.9)
# outer loop
ax.add_patch(FancyBboxPatch((33, 1), 76, 53.5, boxstyle='round,pad=0.3,rounding_size=1.2', fc='#fbfbfa', ec='#52514e', lw=1))
ax.text(71, 52.6, 'Stage 1 - outer loop: 5 repetitions × stratified 5-fold CV on gold (25 outer folds)', ha='center', fontsize=7.2, fontweight='bold')
box(35, 40, 33, 10, 'Outer TRAINING fold (≈354 reviews)\ntext, star rating, teacher probabilities\n(gold labels hidden)', fc=LIGHTBLUE, ec=BLUE)
box(73, 40, 33.5, 10, 'Outer TEST fold (≈89 reviews)\nclean text + 4 perturbation types', fc='#fff4ee', ec=GOLD)
# inner
ax.add_patch(FancyBboxPatch((35, 9), 33, 27.5, boxstyle='round,pad=0.3,rounding_size=1', fc='#ffffff', ec=BLUE, lw=.9, ls='--'))
ax.text(51.5, 34.4, 'Inner loop (training fold only)', ha='center', fontsize=6.9, color=BLUE, fontweight='bold')
box(36.5, 25.5, 30, 7, 'optional synthetic noise on teacher\nlabels (uniform 10-30%, neg→neu,\nneu→neg, feature-dependent)', fs=5.8)
box(36.5, 17.2, 30, 6.6, 'ADEL-Sent / CL / Co-teaching /\nDivideMix-lite: K = 4 inner folds,\nOOF errors, R = 3 rounds', fs=5.8)
box(36.5, 10.2, 30, 5.4, 'corrected labels, weights,\naugmentation → final student', fs=5.8)
arr(51.5, 40, 51.5, 36.9); arr(51.5, 25.5, 51.5, 23.8); arr(51.5, 17.2, 51.5, 15.6)
# evaluation
box(73, 22, 33.5, 11, 'Predict test texts → macro-F1, accuracy\nagainst GOLD labels of the test fold\n(the only gold access for evaluation)', fc='#fff4ee', ec=GOLD, fs=6.4)
arr(89.75, 40, 89.75, 33); arr(66.8, 12.9, 80, 22)
box(73, 4, 33.5, 11, 'Gold-trained upper bound: same student\ntrained on GOLD labels of the training fold\n(reference only; never used by ADEL-Sent)', fc='#ffffff', ec=GOLD, ls='--', fs=6.2)
box(35, 2.5, 33, 5, 'Post-hoc (reporting only): refined-label accuracy\nvs. gold of the training fold', fs=5.9, ls=':', ec=GRAY)
arr(29, 45, 35, 45)
# legend
ax.add_patch(FancyBboxPatch((2, 4), 27, 26, boxstyle='round,pad=0.3,rounding_size=1', fc='#ffffff', ec='#d0cfca', lw=.7))
ax.text(15.5, 27.5, 'Where gold labels are accessed', ha='center', fontsize=6.8, fontweight='bold')
items = [(BLUE, 'never: label refinement, error\nestimation, weighting,\naugmentation, hyper-parameters'),
         (GOLD, 'test-fold scoring only'), (GRAY, 'post-hoc diagnostics only')]
yy = 22
for c, t in items:
    ax.add_patch(FancyBboxPatch((3.5, yy - 1.2), 2.4, 2.4, boxstyle='round,pad=0.1', fc=c, ec=c)); ax.text(7.5, yy, t, fontsize=5.9, va='center')
    yy -= 7 if '\n' in t else 5
save(fig, 'fig2_protocol.png')
print('ok')
