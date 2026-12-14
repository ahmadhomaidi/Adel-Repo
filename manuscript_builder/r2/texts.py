"""All revision-2 text blocks (English). Numbers are read from results/r2 where possible."""
import json, pandas as pd
import os; R2 = os.environ.get('R2_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'r2'))
f3 = lambda x: f'{x:.3f}'

META = ('Manuscript received [PERLU DATA: date — to be completed by the editor]; revised [PERLU DATA: date]; '
        'accepted [PERLU DATA: date]. Date of publication [PERLU DATA: date].')

TABLE_II = [
    ('Positive', 'Praise, satisfaction, gratitude, thanks, prayers or good wishes (*“Sangat membantu pembayaran SPP”*, *“Semoga bermanfaat”*).'),
    ('Negative', 'Complaints about malfunctions, failed features, disappointment or criticism, *including complaints written as a question or a factual report* (*“Kok gak bisa login”*, *“Kode verifikasi tidak muncul”*).'),
    ('Neutral', 'Questions or information requests without a complaint (*“Gimana cara daftarnya?”*) and suggestions without a complaint (*“Mohon ditambah bank BRI”*).'),
    ('Mixed', 'Dominant clause; praise followed by a malfunction complaint after *“tapi/namun”* → negative; praise followed by a suggestion → positive.'),
    ('Unclear', 'Very short or ambiguous (*“Oopppps”*) → neutral with confidence “unsure”.'),
]

REF_FIX = [('D. Arplt', 'D. Arpit'), ('pp. 20331–2034.', 'pp. 20331–20342.'),
           ('vol. 55, no. 7, Feb. 2022,', 'vol. 55, no. 7, pp. 5731–5780, Feb. 2022,')]

ABSTRACT = (
    'Automatic labelling with pretrained language models such as IndoBERT reduces annotation costs in Indonesian sentiment '
    'analysis, but domain shift introduces label noise. This study introduces ADEL-Sent, an iterative framework that combines the '
    'out-of-fold error memory of a single student model with teacher confidence and star ratings to flag suspect labels, which are '
    'softly corrected, down-weighted and excluded from informal-text augmentation. We evaluated it on 443 Google Play reviews of a '
    '*pesantren* service application, labelled by IndoBERT-SmSA and by two human annotators (κ = 0.746), using nested 5 × 5-fold '
    'cross-validation that confined all corrections to training data, against confident learning, co-teaching, DivideMix-lite and a '
    'gold-label-trained model under natural, random, class-dependent and feature-dependent noise. Teacher labels reached 0.831 '
    'accuracy and 0.739 macro-F1; technical complaints labelled as neutral were the main error. Without gold labels, ADEL-Sent '
    'raised label accuracy to 0.868 (macro-F1 0.777); of 37.0 labels changed per run, 25.2 were corrected, 8.8 corrupted and 3.0 '
    'moved between wrong classes. As a training method, ADEL-Sent performed on par with established noisy-label methods and '
    'exceeded standard training under 30% random noise (Hybrid macro-F1 0.690 versus 0.599), but gave no gain under natural teacher '
    'noise and stayed below gold-label training (0.754 versus 0.793), a gap located mainly in negative-class recall (0.544 versus '
    '0.789). Ablation showed that rating-conflict evidence drives the gains, whereas soft correction and weight attenuation are '
    'interchangeable: removing either alone did not reduce macro-F1, whereas removing both cost 8.8 points at 20% noise. A check on '
    '400 reviews of a banking application replicated these patterns. ADEL-Sent is thus a low-cost label-auditing tool; systematic '
    'teacher bias requires additional signals.')

ADJUDICATION = (
    '*Adjudication procedure.* The adjudicator relabelled each of the 55 disputed reviews from the text alone, applying the '
    'guideline rules in a fixed order: (1) any report of a malfunction, failed feature or unresolved problem → negative, also when '
    'it is phrased as a question or a request for help; (2) praise, gratitude or a prayer without such a report → positive; '
    '(3) a question, information request or suggestion without complaint or praise → neutral; (4) mixed reviews → the class of the '
    'dominant clause, with praise followed by *“tapi/namun”* and a malfunction → negative, and praise followed by a suggestion → '
    'positive; (5) very short or unintelligible text → neutral. The adjudicator was blind to star ratings, teacher labels and '
    'ADEL-Sent outputs, and adjudication took place after the v2 design and hyperparameters had been frozen (Table V). '
    'Nevertheless, the adjudicator (the first author) also designed the method, and a single adjudicator can impose a personal '
    'reading of borderline cases, notably the neutral–negative boundary that also dominates the teacher’s errors. We therefore '
    're-scored the results against the 388 reviews on which both annotators agreed and against each annotator’s labels separately. '
    'Teacher macro-F1 was 0.726 on the agreed subset (0.739 with adjudicated labels) and the refined-label macro-F1 of ADEL-Sent v2 '
    'was 0.781 (0.777). For the Hybrid student under natural noise, the difference between ADEL-Sent v2 and Silver-hard was '
    '+1.0 points [−3.4, +5.5] on the agreed subset, +1.5 [−2.0, +5.1] against Annotator 1 and 0.0 [−4.3, +4.2] against Annotator 2 '
    '(+0.2 with adjudicated labels). Across the 18 comparisons of ADEL-Sent v2 with Silver-hard, CL, Co-teaching, DivideMix-lite and '
    'Gold-trained (embedding and Hybrid students; natural and 20% random noise), no comparison changed from a CI that excludes zero '
    'to one that includes zero, or vice versa, under any of the three alternative references. Future annotation rounds will use two '
    'independent adjudicators who did not design the method, with a third person resolving remaining conflicts; the adjudication '
    'log is released with the data.')

FAIRNESS = (
    '*Fairness of the adapted baselines.* Two comparators deviate from their original form, and the resulting biases point in '
    'different directions. (i) Co-teaching [30] exchanges small-loss mini-batches between two deep networks during stochastic '
    'gradient descent, exploiting the tendency of networks to fit clean samples before memorising noisy ones. The logistic-regression '
    'students are fitted to convergence and have no such memorisation phase; we therefore exchange small-loss subsets between two '
    'peers over three rounds, with class-wise selection and a forget rate ramped to τ̂ estimated from the confident joint instead of '
    'the true noise rate. Class-wise selection protects the minority classes and so favours Co-teaching on this imbalanced data, '
    'whereas the coarser round-level selection and the estimated (rather than oracle) forget rate are likely to disadvantage it, '
    'especially under synthetic noise. For IndoBERT-FT, the original two-network, per-batch version was used, so this caveat does '
    'not apply to Table XII. (ii) DivideMix-lite omits MixUp, because TF-IDF vectors and frozen sentence embeddings are not inputs '
    'that can be meaningfully interpolated for these students, and it uses two rounds without warm-up. Since MixUp is an integral '
    'regulariser of the original method [32], its removal most likely biases the comparison in favour of ADEL-Sent, particularly '
    'under high or class-dependent noise; the single significant advantage of ADEL-Sent over DivideMix-lite (negative → neutral '
    'noise, Hybrid student, Table X) is therefore not interpreted as an advantage over the full DivideMix. Conversely, all '
    'comparators received the same class-balancing weights as ADEL-Sent, which favours them, while ADEL-Sent additionally uses star '
    'ratings that the comparators ignore; the comparison is thus between methods together with the evidence each can exploit, not '
    'between identical information sets. Because ADEL-Sent was found to be on par with, not better than, the comparators, none of '
    'these deviations changes the main conclusion.')

READING_GUIDE = (
    '*How to read the statistics.* Four kinds of evidence are reported and they answer different questions. The number of winning '
    'folds (e.g., 22 of 25) shows how consistent the direction of a difference is, but the folds share training data and are not '
    'independent. The corrected 95% CI for one student under one noise condition is the primary inferential result: a difference is '
    'called significant only when this interval excludes zero. The mixed-effects model pools the seven conditions to estimate an '
    'average effect and is not used to claim an advantage in any particular condition. Finally, the Holm–Bonferroni-adjusted '
    'p-values control the family-wise error over all 42 comparisons per student; a difference that is significant for one condition '
    'but not after Holm correction (e.g., ADEL-Sent v2 versus Silver-hard under 20–30% random noise) is reported as consistent but '
    'not confirmatory.')

SCALING = ('For larger datasets the cost of ADEL-Sent grows linearly with the number of reviews and with R × K: with R = 3 and '
           'K = 4 it requires 12 inner student fits plus one final fit, i.e. about 13 times the cost of training the student once, '
           'which keeps the logistic-regression students feasible on a CPU for tens of thousands of reviews; for a fine-tuned '
           'transformer the Hybrid proxy (Section III-E) avoids this multiplication.')

REPO = ('The revision-2 additions—class-wise metrics, the label-change audit and safeguards, the technical-complaint follow-up, '
        'the adjudication sensitivity analysis, the augmentation-audit worksheet and the cross-application protocol with its '
        'annotation template and evaluation script—are in the folders experiments/r2, crossapp and results/r2, together with the '
        'frozen-embedding cache that makes the revision-2 numbers exactly reproducible. The release used for this revision is tagged '
        'v2.0 [PERLU DATA: GitHub release tag URL] and archived at [PERLU DATA: Zenodo DOI].')

# --------------------------------------------------------------- Section III-B audit
A = pd.read_csv(f'{R2}/audit_mitigation_summary.csv', index_col=0)
N = pd.read_csv(f'{R2}/nested_summary.csv'); NH = N[N.student == 'hybrid'].set_index(['cond', 'config'])
def dn(cond, cfg):
    r = NH.loc[(cond, cfg)]; s = f'{100 * r.d_vs_v2:+.1f}'
    return s + ('*' if (r.d_lo > 0 or r.d_hi < 0) else '')
AUDIT_TABLE = [['Rule', 'Changed', 'Fixed', 'Broken', 'W→W', 'Label F1', 'ΔF1 nat.', 'ΔF1 U30']]
for key, name, cfg in [('none (v2 as published)', 'v2 (as published)', None), ('starmatch', '+ rating agrees', 'v2 + mitig. starmatch'),
                       ('double', '+ ≥ 2 evidence', 'v2 + mitig. double'), ('margin:0.2', '+ margin ≥ 0.2', 'v2 + mitig. margin0.2')]:
    r = A.loc[key]
    AUDIT_TABLE.append([name, f'{r.changed:.1f}', f'{r.fixed:.1f}', f'{r.broken:.1f}', f'{r.wrong2wrong:.1f}', f3(r.f1),
                        '–' if cfg is None else dn('none', cfg), '–' if cfg is None else dn('U30', cfg)])
AUDIT_NOTE = ('Columns 2–6: mean of five seeds on all 443 reviews (Hybrid proxy, natural noise); changed = fixed + broken + '
              'wrong→wrong (W→W); gold labels used only for scoring. ΔF1: Hybrid student test macro-F1 minus that of v2 in the nested '
              'protocol (points, 25 outer folds, paired with a v2 run from the same session); * corrected 95% CI excludes zero. '
              'Safeguards revert a class change to the teacher label unless the rule holds; they are post-hoc diagnostics, not part of '
              'the frozen protocol.')
H = NH
AUDIT = (
    '*Risk of incorrect correction.* Table VIII decomposes the 37.0 label changes per run (v2, five seeds): 25.2 fixed a teacher '
    'error, 8.8 broke a correct teacher label and 3.0 moved a wrong label to another wrong class, so that fixed + broken + '
    'wrong→wrong equals 37.0 exactly. Most fixes were neutral → positive (14.4 per run), whereas the broken changes concentrated '
    'on genuine complaints moved from negative to neutral (5.0 of 8.8). Two-thirds of the broken labels had a negative gold label; '
    'their median length was 21 words (12 for fixed changes), and they typically combined praise or a polite request with a '
    'complaint (e.g., *“Daftarx masih susah mohon d kembangkan lagi …”*). Broken changes also rested on weaker evidence than fixed '
    'ones: a rating conflict was present for 50% versus 88%, at least two evidence sources for 66% versus 90%, and the median '
    'student margin p(new) − p(teacher) was 0.47 versus 0.64; 52% overrode a teacher label with confidence ≥ 0.90. Across the five '
    'seeds only 12 distinct reviews were ever broken. We therefore tested three gold-free safeguards that revert a change unless '
    '(a) the new class agrees with the rating-implied class, (b) at least two evidence sources were present, or (c) the margin is at '
    'least 0.2. On the full dataset they reduced broken changes from 8.8 to 2.6, 5.8 and 6.4 at the cost of 5.0, 2.4 and 2.4 fixes, '
    'and slightly raised label macro-F1 (0.784, 0.784 and 0.779 versus 0.777). In the nested protocol, they left the Hybrid '
    f'student’s macro-F1 under natural noise unchanged ({dn("none", "v2 + mitig. starmatch")}, {dn("none", "v2 + mitig. double")} and '
    f'{dn("none", "v2 + mitig. margin0.2")} points) but became harmful as random noise increased: the two-evidence rule cost '
    f'{abs(100 * H.loc[("U20", "v2 + mitig. double")].d_vs_v2):.1f} points at 20% noise and '
    f'{abs(100 * H.loc[("U30", "v2 + mitig. double")].d_vs_v2):.1f} points at 30% noise (95% CI '
    f'[{100 * H.loc[("U30", "v2 + mitig. double")].d_lo:.1f}, {100 * H.loc[("U30", "v2 + mitig. double")].d_hi:.1f}]), because '
    'synthetic flips carry a confident teacher label and often only one piece of evidence. Incorrect corrections can therefore be '
    'reduced without gold labels, but only by giving up part of the recovery of real errors; the appropriate rule depends on the '
    'expected type of noise, and none was added to the frozen protocol. In practice, changes without rating support or with a small '
    'margin are the natural candidates for manual verification.')

# --------------------------------------------------------------- Section III-C class-wise
S = pd.read_csv(f'{R2}/perclass_summary.csv'); S = S[S.student == 'hybrid']
def g(cond, model, cls, met): return S[(S.cond == cond) & (S.model == model) & (S.cls == cls)][met].iloc[0]
CLASS_TABLE = [['Method', 'Cond.', 'Neu P', 'Neu R', 'Neu F1', 'Neg P', 'Neg R', 'Neg F1']]
NAMES = [('Silver-hard', 'Silver-hard'), ('CL', 'CL'), ('Co-teaching', 'Co-teaching'), ('DivideMix-lite', 'DivideMix-lite'),
         ('ADEL-Sent v2', 'ADEL-Sent v2'), ('Gold-trained (upper bound)', 'Gold-trained†')]
for cond, lab in [('none', 'Nat.'), ('U20', 'U20')]:
    for m_, nm in NAMES:
        if cond == 'U20' and m_.startswith('Gold'): continue
        CLASS_TABLE.append([nm, lab] + [f3(g(cond, m_, c, k)) for c in ('Neutral', 'Negative') for k in ('P', 'R', 'F1')])
CLASS_NOTE = ('Nat.: natural teacher noise; U20: 20% uniform noise. Positive-class F1 ranged from 0.939 to 0.950 under natural noise '
              'for all methods. † Upper bound trained with gold labels. 95% CIs, the embedding and TF-IDF students and the IndoBERT-FT '
              'student are given in the repository (results/r2/perclass_summary.csv).')
C = pd.read_csv(f'{R2}/perclass_compare.csv')
def cc(cond, cls, vs, st='hybrid'):
    return C[(C.student == st) & (C.cond == cond) & (C.cls == cls) & (C.vs == vs)].iloc[0]
gneg = cc('none', 'Negative', 'Gold-trained (upper bound)'); gneu = cc('none', 'Neutral', 'Gold-trained (upper bound)')
u_neu = cc('U20', 'Neutral', 'Silver-hard'); u_neg = cc('U20', 'Negative', 'Silver-hard')
SB = pd.read_csv(f'{R2}/perclass_summary.csv'); SB = SB[(SB.student == 'indobert-ft') & (SB.cls == 'Negative')].set_index('model')
CLASSWISE = (
    '*Class-wise performance.* Because macro-F1 averages three very unequal classes, Table XI reports the class-wise precision, '
    'recall and F1 of the Hybrid student. The positive class is easy for every method (F1 0.939–0.950 under natural noise). Under '
    'natural noise all silver-trained methods share one profile: neutral recall is high (0.76–0.78) but neutral precision low '
    '(0.56–0.59), whereas negative recall is low (0.45–0.59) and negative precision high (0.83–0.86); negative reviews are absorbed '
    f'by the neutral class. ADEL-Sent v2 does not change this profile (negative F1 {f3(g("none", "ADEL-Sent v2", "Negative", "F1"))} '
    f'[{f3(g("none", "ADEL-Sent v2", "Negative", "F1_lo"))}, {f3(g("none", "ADEL-Sent v2", "Negative", "F1_hi"))}] versus '
    f'{f3(g("none", "Silver-hard", "Negative", "F1"))} for Silver-hard). The gold-trained student reaches a negative recall of '
    f'{f3(g("none", "Gold-trained (upper bound)", "Negative", "R"))} and a negative F1 of {f3(g("none", "Gold-trained (upper bound)", "Negative", "F1"))}; '
    f'the gap between ADEL-Sent v2 and this upper bound lies in the negative class ({100 * gneg["diff"]:.1f} points '
    f'[{100 * gneg.lo:.1f}, {100 * gneg.hi:.1f}], unadjusted p = {gneg.p:.3f}, Holm-adjusted p = {gneg.p_holm:.3f} over the ten '
    f'class-wise comparisons), whereas neutral F1 does not differ ({100 * gneu["diff"]:+.1f} points [{100 * gneu.lo:.1f}, {100 * gneu.hi:+.1f}]). '
    'The IndoBERT-FT student shows the same pattern on the five folds with stored predictions (negative recall: Silver-hard '
    f'{f3(SB.loc["Silver-hard"].R)}, ADEL-Sent v2 {f3(SB.loc["ADEL-Sent v2"].R)}, Gold-trained {f3(SB.loc["Gold-trained (upper bound)"].R)}). '
    f'Under 20% random noise, ADEL-Sent v2 raised neutral and negative F1 relative to Silver-hard ({100 * u_neu["diff"]:+.1f} and '
    f'{100 * u_neg["diff"]:+.1f} points; {u_neu.wins} and {u_neg.wins} of 25 folds), but both CIs include zero and the values remained close '
    'to those of CL and DivideMix-lite. Class imbalance therefore does not hide a benefit on the minority classes; rather, the '
    'minority negative class is precisely where neither ADEL-Sent nor the comparators recover from systematic teacher bias.')

PROXY = (
    'To test the validity of the proxy, ADEL-Sent v2 was run twice on the same outer folds: once with the error from the Hybrid '
    'proxy and once with the *out-of-fold* error generated by IndoBERT-FT itself (13 fine-tuning runs per fold). In the first round, '
    'both error sources produced the same *out-of-fold* predictions for 90.8% of the samples (κ = 0.812), with OOF accuracies '
    'against the gold labels of 0.850 (proxy) and 0.843 (IndoBERT-FT). The final-round suspect sets overlapped little (Jaccard 0.172 '
    'and 0.160), yet the corrected labels agreed for 94.6% and 96.0% of the samples and had the same accuracy (0.863 versus 0.862 on '
    'average). These numbers are not contradictory, because they have different denominators. In fold 0 the proxy flagged '
    '|*S*_{p}| = 12 and IndoBERT-FT |*S*_{s}| = 22 reviews in the last round, so *J* = |*S*_{p} ∩ *S*_{s}| / |*S*_{p} ∪ *S*_{s}| = 5/29 = 0.17, '
    'whereas label agreement is computed over all *n* = 354 training reviews. A label can differ between the two runs only if at '
    'least one run changed it, so 1 − agreement ≤ |*C*_{p} ∪ *C*_{s}| / *n*, where *C* is the set of reviews whose class was changed in '
    'any round. Each run changes only about 9% of the reviews, so the two label vectors can differ on at most about 17% of them '
    'regardless of how the last-round suspect sets overlap, and the observed disagreement (4.0–5.4%) is well below this bound. '
    'Moreover, the last-round suspect set is a transient quantity: most labels have already been corrected in rounds 1–2 and are no '
    'longer suspects in round 3. The macro-F1 of the final IndoBERT-FT student was 0.806 with the proxy and 0.762 with its own errors '
    '(Table XIII), at one-eleventh of the computational cost. Because this check covers only two folds of one repetition under natural '
    'noise, it shows that the proxy produced similar corrected labels and did not degrade the final model on these folds; it does not '
    'show that the proxy reproduces the error pattern of IndoBERT-FT. The Hybrid proxy is therefore a computationally efficient '
    'approximation of the final model’s error signal, not an equivalent substitute, and its validity under synthetic noise and on '
    'more folds remains to be tested.')

AUGMENT = (
    'The augmentation was checked by comparing model predictions on each original text and its augmented variants (Section II-F). '
    'This is a model-based consistency check, not a human verification of semantic preservation: it measures whether a model’s '
    'predicted class is unchanged, and a model can be stable on a variant whose meaning has shifted or unstable on a variant whose '
    'meaning is intact. Of the 1,772 training augmentation variants, the teacher’s predicted label was unchanged for 90.0%, and the '
    'prediction of an embedding classifier trained on the gold labels was unchanged for 92.3% (96.0% positive, 85.9% neutral, 82.7% '
    'negative). For the test perturbations, the classifier’s predictions remained the same for 93.5% (typos), 95.5% (emojis), 96.4% '
    '(code-mixing) and 97.1% (regional variants) of the texts. A further 21.4% of the training variants were identical to their source '
    'because no random operation fired, typically for very short reviews, which inflates these consistency rates. Prediction changes '
    'were more frequent for neutral and negative reviews, especially short ones in which a keyword was mistyped or deleted, so some '
    'variants do alter the intended sentiment; we therefore do not claim that every generated variant preserves sentiment. The risk '
    'is limited by design rather than eliminated: augmented samples receive half weight (α = 0.5), in v2 only non-suspect samples '
    'are augmented, and removing augmentation altogether changed student macro-F1 by at most 0.8 points in either direction (Fig. 9). '
    'To quantify semantic preservation directly, two annotators who did not see the source label audited *n* = 100 non-identical '
    'variants stratified by source class (34 positive, 33 neutral and 33 negative; seed 2026). Both auditors judged 95 variants to keep '
    'the sentiment of their source (95.0%, Wilson 95% CI [88.8, 97.8]), and each auditor alone judged 96 (96.0% [90.2, 98.4]). Observed '
    'agreement was 96%, but Cohen’s κ was only 0.49 because almost all items fell into one category—the known prevalence effect of κ—so '
    'the individual rates are reported alongside the joint rate. The non-preserved variants show two failure modes: typo operations '
    'that destroy one- or two-word reviews (*“Bgus”* → *“bus”*, *“best”* → *“bet”*, *“sangat membantu...”* → *“sngt”*), and token '
    'deletion that removes a negation (*“gak pernah ada respont”* → *“pernah adaa respont”*), which reverses the meaning of a complaint. '
    'About one variant in twenty therefore does not preserve sentiment, which is consistent with the model-based check and supports '
    'the reduced weight of augmented samples; future versions should protect very short reviews and negation words from the typo and '
    'deletion operations. The audit covers 100 of the 1,772 variants, and the worksheets and scoring script are released.')

ABL_E = 'emb'
ABLATION = (
    'With 20% random noise, the most decisive component is the rating information: removing it changes macro-F1 by −5.0 '
    '[−10.6, +0.7] points (embedding) and −4.0 [−8.1, +0.2] points (Hybrid); the direction is consistent, although the CI still '
    'slightly includes zero. Corrupted labels are assigned a confidence of 0.95 (above τ = 0.90), so the confidence trigger is '
    'inactive and rating conflicts become the main evidence that separates corrupted from correct labels. In contrast, removing soft '
    'correction alone (+3.7 [−2.8, +10.2] points, embedding; +0.4 [−5.2, +6.0] points, Hybrid) or weight attenuation alone (+0.1 and '
    '+0.5 points) did not reduce performance. This does not mean that handling suspects is unnecessary. In a follow-up run in which '
    'suspects were still detected but neither corrected nor down-weighted, macro-F1 at 20% noise fell by '
    f'{abs(100 * NH.loc[("U20", "v2 - correction - reweight")].d_vs_v2):.1f} points '
    f'[{100 * NH.loc[("U20", "v2 - correction - reweight")].d_lo:.1f}, {100 * NH.loc[("U20", "v2 - correction - reweight")].d_hi:.1f}] (Hybrid) and '
    f'{abs(100 * N[(N.student == "emb") & (N.cond == "U20") & (N.config == "v2 - correction - reweight")].d_vs_v2.iloc[0]):.1f} points '
    f'[{100 * N[(N.student == "emb") & (N.cond == "U20") & (N.config == "v2 - correction - reweight")].d_lo.iloc[0]:.1f}, '
    f'{100 * N[(N.student == "emb") & (N.cond == "U20") & (N.config == "v2 - correction - reweight")].d_hi.iloc[0]:.1f}] (embedding), and at 30% '
    f'noise by {abs(100 * NH.loc[("U30", "v2 - correction - reweight")].d_vs_v2):.1f} and '
    f'{abs(100 * N[(N.student == "emb") & (N.cond == "U30") & (N.config == "v2 - correction - reweight")].d_vs_v2.iloc[0]):.1f} points, whereas under '
    'natural noise the change was within ±0.6 points. Soft correction and weight attenuation are therefore interchangeable ways of '
    'neutralising a detected suspect: either one suffices, and each matters only when the other is absent. The individual '
    'contributions are thus: rating-conflict detection, the main source of the gains under random noise; label correction and weight '
    'attenuation, jointly necessary but mutually redundant; augmentation, no measurable effect (at most 0.8 points in either '
    'direction); and class balancing, important for the TF-IDF student and under negative → neutral noise. These results correct the '
    'first revision, which attributed the gains to weight attenuation specifically; label correction remains useful because it '
    'produces auditable refined labels (Section III-B).')

TF = json.load(open(f'{R2}/tech_followup.json')); sl = TF['neutral & keyword & problem cue']; rf = TF['refinement']
TECH = (
    '*Follow-up study: a technical-complaint signal.* To examine how the framework could handle these cases, we ran a follow-up '
    'study that is kept separate from the frozen protocol, because its keyword signal was designed after the error analysis above '
    'and its results are therefore optimistic. A review is flagged when the teacher labels it neutral and it contains both a technical '
    'keyword (*login*, *daftar*/*regist*, *verifikasi*, *kode*/*OTP*, *nomor*, *password*, *akun*, *error*, *gagal*) and a problem cue '
    '(e.g., *“tidak/gak bisa”*, *“belum muncul”*, *“gagal”*, *“error”*). Used as a targeted audit list, the flag selects '
    f'{sl["size"]} of the {TF["teacher_neutral_total"]} teacher-neutral reviews, of which {sl["gold_neg"]} are gold-negative (precision '
    f'{sl["precision_neg"]:.3f}, versus {TF["random teacher-neutral audit: expected precision"]:.2f} for a random audit of teacher-neutral reviews), '
    f'covering {sl["gold_neg"]} of the {TF["teacher_neu_to_neg_errors"]} negative → neutral teacher errors. Used inside ADEL-Sent as an '
    'additional suspect rule—flagged reviews are corrected with the low-rating prior even when the student agrees with the teacher, '
    'because the student shares the teacher’s bias—it raised refined-label accuracy from '
    f'{rf["ADEL-Sent v2"]["acc"]:.3f} to {rf["v2 + tech signal"]["acc"]:.3f}, macro-F1 from {rf["ADEL-Sent v2"]["f1"]:.3f} to '
    f'{rf["v2 + tech signal"]["f1"]:.3f} and negative recall from {rf["ADEL-Sent v2"]["neg_recall"]:.3f} to {rf["v2 + tech signal"]["neg_recall"]:.3f}, '
    f'without increasing broken changes ({rf["v2 + tech signal"]["broken"]:.1f} versus {rf["ADEL-Sent v2"]["broken"]:.1f}). In the nested protocol it '
    f'increased the Hybrid student’s macro-F1 under natural noise from {NH.loc[("none", "v2")].f1:.3f} to {NH.loc[("none", "v2 + tech signal")].f1:.3f} '
    f'({100 * NH.loc[("none", "v2 + tech signal")].d_vs_v2:+.1f} points [{100 * NH.loc[("none", "v2 + tech signal")].d_lo:.1f}, '
    f'{100 * NH.loc[("none", "v2 + tech signal")].d_hi:+.1f}], {NH.loc[("none", "v2 + tech signal")].wins} of 25 folds) and its negative F1 by '
    f'{100 * NH.loc[("none", "v2 + tech signal")].d_neg:.1f} points [{100 * NH.loc[("none", "v2 + tech signal")].d_neg_lo:.1f}, '
    f'{100 * NH.loc[("none", "v2 + tech signal")].d_neg_hi:+.1f}]; neither CI excludes zero. These results suggest that the weakness of ADEL-Sent '
    'under natural noise reflects a missing signal rather than a flaw of the error-memory mechanism, and that a domain lexicon is a '
    'cheap remedy; confirming this requires a lexicon fixed on a separate development sample and evaluation on a second application.')

DISC1_FULL = None
DISC1 = None
DISC4_FULL = (
    '**4) Novelty and when ADEL-Sent is useful:** Relative to CL, Co-teaching and DivideMix (Table III), ADEL-Sent differs in three '
    'respects. (i) Detection: CL, Co-teaching and DivideMix decide which labels are noisy from the model’s own loss or predicted '
    'probabilities alone, whereas ADEL-Sent requires a disagreement of the *out-of-fold* student together with at least one piece of '
    'evidence that is external to the model (teacher confidence, rating conflict) or accumulated over rounds (EMA error). '
    '(ii) Handling: CL discards samples, Co-teaching ignores them per batch and DivideMix relabels them through semi-supervised '
    'training with two networks; ADEL-Sent keeps every sample, corrects it softly with the rating prior and attenuates its weight, so '
    'its output is an auditable refined label set as well as a model. (iii) Cost: one student, no mixture model and no MixUp. The '
    'ablation shows that the external evidence, not the correction formula, makes the difference; the novelty therefore lies in '
    'using inexpensive metadata to gate noisy-label handling, not in a new correction rule. The results also identify when this is '
    'effective: when the noise is partly random or related to teacher confidence, so that student disagreement and external evidence '
    'co-occur (U20, U30 and FD20: training-label accuracy +7.1 to +22.0 points; student performance on par with the best comparator, '
    'and above standard training at 30% noise with a CI that excludes zero), and when an auditable label set is needed. It is not '
    'effective when the noise is systematic and shared by the student—consistent class-dependent flips or the teacher’s '
    'negative → neutral bias on technical complaints—because the disagreement condition in (5) is then rarely met; there it performs '
    'like standard training, and a domain signal (Section III-I) or a small set of trusted labels is required. Compared with CL, '
    'which discards samples, ADEL-Sent retains the entire dataset, a useful property for datasets of a few hundred reviews.')

LIMITS_FULL = (
    '**7) Limitations:** The data come from a single application with 443 reviews, which leads to high inter-fold variance and wide '
    'confidence intervals; generalisation to other domains has not been tested. To make this test straightforward, the repository '
    'contains a cross-application protocol (an Indonesian Google Play application from a different domain, 300–500 reviews sampled '
    'by rating stratum, the same annotation template, κ with a bootstrap CI and the frozen pipeline) and a script that produces the '
    'tables of this paper for a new dataset. Its first application, to BRImo (item 7), replicated the main patterns, but one '
    'additional application with few neutral reviews cannot establish generalisation to other domains. Gold labels were '
    'adjudicated by a single person who also designed the method; the sensitivity analysis in Section II-D shows that no conclusion '
    'depends on the 55 adjudicated reviews, but a single adjudicator remains a potential source of bias. Augmentation validity was '
    'audited by humans on only 100 of the 1,772 variants. IndoBERT-FT was evaluated on fewer folds owing to CPU limitations, and the proxy analysis '
    'covered only two folds. DivideMix was implemented without MixUp, and co-teaching for the LR students is an adaptation '
    '(Section II-G). Re-running v2 with re-computed frozen embeddings reproduced the natural-noise Hybrid results exactly but shifted '
    'synthetic-noise means by up to 0.7 points through floating-point differences; all follow-up comparisons are therefore paired '
    'with a v2 run from the same session, and the embedding cache is released. Finally, the v2 design was developed after observing '
    'v1 on temporary reference labels; the human gold labels were collected after the design and hyperparameters had been frozen.')

CONCLUSION = (
    'This study proposes ADEL-Sent, an error-based adaptive learning framework for Indonesian sentiment analysis trained on '
    'IndoBERT’s automatic labels, and evaluates it with a nested protocol that strictly separates access to gold labels. On 443 app '
    'reviews, IndoBERT’s automatic labels reached a macro-F1 of 0.739, the main error being technical complaints labelled as neutral. '
    'Without gold labels, ADEL-Sent raised label accuracy to 0.868 and macro-F1 to 0.777, while corrupting 8.8 of the 37.0 labels it '
    'changed per run; gold-free safeguards can lower this number, but at the cost of correct fixes under high noise. As a training '
    'method, ADEL-Sent is on par with confident learning, co-teaching and DivideMix-lite and better than standard training only under '
    'high random noise with IndoBERT-based students (CI excluding zero at 30% noise); it does not improve performance under natural '
    'teacher noise, where the remaining gap to gold-label training lies almost entirely in negative-class recall; a check on a banking '
    'application reproduced the label-refinement gain and the parity with established methods. The gains come from '
    'rating-conflict evidence, with soft correction and weight attenuation acting as interchangeable ways of handling detected '
    'suspects. ADEL-Sent is thus best used as a low-cost label-auditing step, combined with a domain signal for systematic teacher bias.')

FUTURE = (
    'Future research will (1) incorporate signals that target technical complaints—a complaint lexicon fixed on a development '
    'sample, LLM annotations or a small set of trusted labels; (2) apply the released cross-application protocol to further '
    'Indonesian applications from other domains, with rating-stratified samples, and to larger datasets using GPUs, including comparisons with the full versions of '
    'DivideMix and SelfMix; (3) complete the human audit of augmentation variants and use two independent adjudicators; and '
    '(4) evaluate a richer variety of informal language, such as sarcasm and the mixing of regional dialects.')

import os
BR = os.environ.get('BRIMO_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'crossapp', 'brimo'))
_r = json.load(open(f'{BR}/report.json')); _S = pd.read_csv(f'{BR}/nested_summary.csv').set_index(['student', 'model']); _C = pd.read_csv(f'{BR}/nested_compare.csv').set_index(['student', 'vs'])
_a = _r['agreement']; _t = _r['teacher']; _f = _r['refinement_v2']; _dm = _C.loc[('hybrid', 'DivideMix-lite')]
CROSSAPP = (
    '*7) Cross-application check:* To test whether the findings transfer beyond the *pesantren* application, the frozen pipeline '
    '(no re-tuning) was applied to 400 Google Play reviews of BRImo, the mobile-banking application of Bank Rakyat Indonesia, '
    f'annotated with the same template by two annotators (κ = {_a["kappa"]:.3f}, 95% bootstrap CI [{_a["kappa_ci95"][0]:.3f}, '
    f'{_a["kappa_ci95"][1]:.3f}]; {_a["n_disagree"]} disagreements resolved by two adjudicators). The sample deviates from the protocol '
    'in one respect: it was not stratified by rating, so 3-star reviews (8) and neutral gold labels '
    f'({_a["gold_distribution"][1]}; {_a["gold_distribution"][0]} positive, {_a["gold_distribution"][2]} negative) are scarce, which '
    f'makes neutral F1 very unstable. The main patterns replicated. The teacher reached {_t["acc"]:.3f} accuracy and '
    f'{_t["macro_f1"]:.3f} macro-F1, and its dominant error was again negative reviews labelled as neutral (13 of 75), typically login, '
    'registration and failed-transaction complaints. Without gold labels, ADEL-Sent v2 raised label accuracy to '
    f'{_f["acc"]:.3f} and macro-F1 to {_f["macro_f1"]:.3f} (five seeds); of {_f["changed"]:.1f} changes per run, {_f["fixed"]:.1f} '
    f'fixed an error, {_f["broken"]:.1f} broke a correct label and {_f["wrong2wrong"]:.1f} moved between wrong classes. As a training '
    f'method it was again on par with the comparators: macro-F1 {_S.loc[("hybrid", "ADEL-Sent v2")].f1:.3f} (Hybrid) and '
    f'{_S.loc[("emb", "ADEL-Sent v2")].f1:.3f} (embedding) versus {_S.loc[("hybrid", "Silver-hard")].f1:.3f} and '
    f'{_S.loc[("emb", "Silver-hard")].f1:.3f} for Silver-hard and {_S.loc[("hybrid", "CL")].f1:.3f} and {_S.loc[("emb", "CL")].f1:.3f} '
    'for CL. All corrected CIs of the differences included zero except the advantage over DivideMix-lite with the Hybrid student '
    f'({100 * _dm["diff"]:+.1f} points [{100 * _dm.lo:+.1f}, {100 * _dm.hi:+.1f}], Holm p = {_dm.p_holm:.3f}), which reflects the '
    f'collapse of DivideMix-lite on the neutral class (neutral F1 {_S.loc[("hybrid", "DivideMix-lite")].f1_neu:.3f}). The gold-trained '
    f'student was not an upper bound here ({_S.loc[("hybrid", "Gold-trained")].f1:.3f} Hybrid, {_S.loc[("emb", "Gold-trained")].f1:.3f} '
    'embedding), because 12 neutral examples are too few to learn that class. This check covers one additional application with a '
    'different class balance; it supports the label-refinement and parity findings but cannot by itself establish generalisation.')
