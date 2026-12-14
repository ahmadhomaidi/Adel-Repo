"""Response letter for JOIV revision 2 (English)."""
import json, docx
from docx.shared import Pt, Cm, RGBColor
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import texts as T

NH = T.NH; N = T.N
def d_(cond, cfg, st='hybrid'):
    r = N[(N.student == st) & (N.cond == cond) & (N.config == cfg)].iloc[0]
    return f'{100 * r.d_vs_v2:+.1f} [{100 * r.d_lo:+.1f}, {100 * r.d_hi:+.1f}]'

A = [
 ('A1', 'Evaluation limited to 443 reviews of one application; clarify limitations and provide evidence of generalisability.',
  'We agree that one application cannot establish generalisability. (i) Limitations state this explicitly. (ii) We added a cross-application '
  'protocol (different-domain Indonesian Google Play app, 300–500 reviews, blind two-annotator template, κ with bootstrap CI, two adjudicators, '
  'frozen v2 hyper-parameters, nested 5×5 evaluation) and a script that produces all tables for a new dataset. (iii) We applied it to 400 '
  f'reviews of BRImo (mobile banking; κ = {T._a["kappa"]:.3f} [{T._a["kappa_ci95"][0]:.3f}, {T._a["kappa_ci95"][1]:.3f}]). The main patterns '
  f'replicated: the teacher’s dominant error was again negative→neutral (13 of 75 negatives); ADEL-Sent raised label accuracy from '
  f'{T._t["acc"]:.3f} to {T._f["acc"]:.3f} (macro-F1 {T._t["macro_f1"]:.3f}→{T._f["macro_f1"]:.3f}; {T._f["fixed"]:.1f} fixed, {T._f["broken"]:.1f} broken, '
  f'{T._f["wrong2wrong"]:.1f} wrong→wrong of {T._f["changed"]:.1f} changes); student performance was on par with Silver-hard, CL and Co-teaching '
  '(all CIs include zero). The sample was not rating-stratified and has only 12 neutral reviews, which we report as a deviation.',
  'Sec. III-J(7) (new item: cross-application check); Sec. III-J(8) Limitations; Abstract; Sec. IV; results/crossapp/brimo/; crossapp/protocol_crossapp.md',
  'One additional application does not establish cross-domain generalisation; no claim beyond replication of the label-refinement and parity findings.'),
 ('A2', 'Clarify the novelty relative to Confident Learning, Co-teaching and DivideMix.',
  'Discussion item 4 was rewritten around three concrete differences (Table III): (i) detection requires student disagreement plus '
  'evidence that is external to the model (teacher confidence, rating conflict) or accumulated over rounds, whereas CL/Co-teaching/'
  'DivideMix use only the model’s own loss or probabilities; (ii) suspects are kept, softly corrected and down-weighted, so the output '
  'is an auditable refined label set, whereas CL discards, Co-teaching ignores per batch and DivideMix relabels through semi-supervised '
  'training with two networks; (iii) one student, no mixture model, no MixUp. Using the new ablation, we state that the novelty lies in '
  'using inexpensive metadata to gate noisy-label handling, not in a new correction rule.',
  'Sec. I (last sentence of novelty paragraph); Table III; Sec. III-J(4)',
  'We do not claim that ADEL-Sent is a better noisy-label learner than CL, Co-teaching or DivideMix.'),
 ('A3', 'Justify modifications of Co-teaching and DivideMix-lite and discuss their impact on fairness.',
  'New paragraph “Fairness of the adapted baselines” in Sec. II-G. Co-teaching (LR students): subset exchange over three rounds with '
  'class-wise selection and a forget rate ramped to τ̂ from the confident joint; class-wise selection favours Co-teaching on imbalanced '
  'data, whereas round-level selection and the estimated (not oracle) forget rate likely disadvantage it; the IndoBERT-FT run used the '
  'original two-network per-batch version. DivideMix-lite: MixUp omitted because TF-IDF/frozen-embedding inputs cannot be meaningfully '
  'interpolated for these students, two rounds, no warm-up; this most likely biases the comparison in favour of ADEL-Sent, so the only '
  'significant advantage over DivideMix-lite (N→Ne, Hybrid) is explicitly not read as an advantage over full DivideMix. All comparators '
  'received the same class balancing (favours them); ADEL-Sent additionally uses ratings (favours ADEL-Sent).',
  'Sec. II-G (new paragraph); Sec. III-J(8)',
  'No claim of superiority over the original Co-teaching/DivideMix; the comparison is between methods with the evidence each can use.'),
 ('A4', 'ADEL-Sent does not consistently outperform existing methods under natural noise; explain strengths, limitations and conditions of effectiveness.',
  'We agree and state it plainly in the abstract, results and conclusion. Discussion item 4 now specifies the conditions: effective when '
  'noise is partly random or confidence-related so that student disagreement and external evidence co-occur (U20, U30, FD20: '
  'training-label accuracy +7.1 to +22.0 points; student parity with the best comparator; above standard training at 30% noise with a '
  'CI excluding zero) and when an auditable label set is required; not effective when noise is systematic and shared by the student '
  '(class-dependent flips, the teacher’s negative→neutral bias), because the disagreement condition in Eq. (5) is rarely met. The new '
  'class-wise analysis (A5) and the follow-up on technical complaints (A7) show where the natural-noise gap comes from and how a domain '
  'signal can address it.',
  'Abstract; Sec. III-C; Sec. III-J(1),(4); Sec. IV',
  'No claim of improvement under natural teacher noise.'),
 ('A5', 'More detailed class-wise analysis, particularly neutral and negative, given class imbalance.',
  'New Table XI and paragraph “Class-wise performance” (Sec. III-C): precision, recall and F1 of the Hybrid student for neutral and '
  'negative classes under natural and 20% random noise, for Silver-hard, CL, Co-teaching, DivideMix-lite, ADEL-Sent v2 and Gold-trained; '
  'corrected 95% CIs and paired comparisons with Holm correction are in the repository for all three students and IndoBERT-FT. All '
  'silver-trained methods share one profile (neutral recall 0.76–0.78 but precision 0.56–0.59; negative recall 0.45–0.59 but precision '
  f'0.83–0.86). The gap of ADEL-Sent v2 to Gold-trained lies in the negative class ({100 * T.gneg["diff"]:.1f} points '
  f'[{100 * T.gneg.lo:.1f}, {100 * T.gneg.hi:.1f}], Holm p = {T.gneg.p_holm:.3f}); neutral F1 does not differ. IndoBERT-FT shows the same '
  'pattern (negative recall 0.579 / 0.610 / 0.806 for Silver-hard / v2 / Gold-trained).',
  'Sec. III-C (new paragraph, Table XI); results/r2/perclass_*.csv; experiments/r2/r2_perclass.py',
  'No claim that ADEL-Sent improves minority-class performance under natural noise; the U20 gains in neutral/negative F1 have CIs including zero.'),
 ('A6', 'Risk of incorrectly modifying initially correct labels; how can these errors be minimised?',
  'New audit (Sec. III-B, Table VIII). Changes per run decompose exactly: 37.0 = 25.2 fixed + 8.8 broken + 3.0 wrong→wrong. Broken '
  'changes are mostly genuine complaints moved negative→neutral (5.0 of 8.8), long mixed reviews (median 21 words), with weaker '
  'evidence than fixes (rating conflict 50% vs 88%; ≥ 2 evidence 66% vs 90%; median margin 0.47 vs 0.64); only 12 distinct reviews '
  'were ever broken across five seeds. Three gold-free safeguards were tested: rating agreement, ≥ 2 evidence sources, margin ≥ 0.2. They '
  'cut broken changes to 2.6 / 5.8 / 6.4 at the cost of 5.0 / 2.4 / 2.4 fixes, and in the nested protocol left natural-noise macro-F1 '
  f'unchanged but hurt under high random noise (≥ 2 evidence at U30: {d_("U30", "v2 + mitig. double")} points). We therefore report the '
  'trade-off, recommend manual checking of changes without rating support or with small margins, and keep the frozen protocol unchanged.',
  'Sec. III-B (new paragraph, Table VIII); results/r2/audit_*; experiments/r2/r2_audit_changes.py, adel_r2.py',
  'Safeguards are post-hoc diagnostics, not adopted into the evaluated method; no claim that incorrect corrections can be eliminated.'),
 ('A7', 'Deeper analysis of technical-complaint errors and how the framework could better handle them.',
  'Besides the existing error analysis, we added a follow-up study kept separate from the frozen protocol (the keyword signal was '
  'designed after the error analysis, so results are optimistic). As a targeted audit list (teacher-neutral + technical keyword + problem '
  'cue) it selects 24 of 96 teacher-neutral reviews with 15 gold negatives (precision 0.625 vs 0.25 for random audit), covering 15 of the '
  '24 negative→neutral teacher errors. Inside ADEL-Sent it raised refined-label macro-F1 from 0.777 to 0.809 and negative recall from '
  f'0.597 to 0.730 without more broken changes, and Hybrid student macro-F1 from 0.754 to 0.794 ({d_("none", "v2 + tech signal")} points, '
  '21/25 folds), CI including zero. The class-wise analysis (A5) locates the remaining gap in negative recall.',
  'Sec. III-I (new paragraph); Sec. III-J(2); results/r2/tech_*; experiments/r2/r2_techcomplaint.py',
  'No claim that the lexicon generalises; it must be fixed on a separate development sample and tested on a second app.'),
 ('A8', 'Clearer interpretation of statistical results, especially significance of improvements over competing methods.',
  'New paragraph “How to read the statistics” (Sec. II-I) distinguishing (i) consistency of direction across folds, (ii) corrected 95% '
  'CI per student × condition (the primary inferential result), (iii) the mixed-effects model (an average over conditions, not used for '
  'condition-specific claims) and (iv) Holm–Bonferroni over 42 comparisons per student. Wording in Results/Discussion was aligned: '
  '“significantly better” is now used only where the corrected CI excludes zero, and results significant per condition but not after Holm '
  '(e.g., v2 vs Silver-hard at 20–30% noise) are called consistent but not confirmatory.',
  'Sec. II-I (heading renamed “Statistical Analysis”); Sec. III-C; Sec. III-J(1)',
  'No claim of significant superiority over CL, Co-teaching or DivideMix-lite.'),
 ('A9', 'Explain the individual contributions of rating-conflict detection, weight attenuation, label correction and augmentation.',
  'Sec. III-G was rewritten and reconciled with the abstract and conclusion. Rating information: −5.0 (embedding) and −4.0 (Hybrid) '
  'points at U20 when removed. Removing correction alone (+3.7 / +0.4) or weight attenuation alone (+0.1 / +0.5) did not reduce '
  'performance; a new joint ablation (suspects detected but neither corrected nor down-weighted) reduced Hybrid macro-F1 by '
  f'{d_("U20", "v2 - correction - reweight")} points at U20 and {d_("U30", "v2 - correction - reweight")} at U30 (embedding: '
  f'{d_("U20", "v2 - correction - reweight", "emb")} and {d_("U30", "v2 - correction - reweight", "emb")}), with ≤ 0.6 points under natural '
  'noise. Thus correction and attenuation are interchangeable handling mechanisms; augmentation had no measurable effect (≤ 0.8 points); '
  'class balancing matters for TF-IDF and N→Ne. The R1 statement that weight attenuation was among the most influential components was '
  'corrected in the abstract, ablation section, discussion and conclusion.',
  'Abstract; Sec. III-G; Sec. III-J(4); Sec. IV; results/r2/nested_summary.csv',
  'No claim that weight attenuation alone, or label correction alone, is responsible for the gains.'),
 ('A10', 'Ensure the shared code and dataset are accessible; sufficient implementation details for reproducibility and larger datasets.',
  'The repository now contains all revision-2 scripts and per-fold results, the frozen-embedding cache (needed for exact reproduction; '
  'we found that re-computed embeddings shift synthetic-noise means by up to 0.7 points), the cross-application pipeline, and a release '
  'tag. A sentence on computational scaling was added (cost linear in reviews and in R × K = 12 inner fits + 1 final fit; Hybrid proxy for '
  'transformers). Section headings were corrected (“Implementation and Computational Cost”, “Data and Code Availability”).',
  'Sec. II-J, II-K; Table XV; repository README (revision-2 section)',
  'Release tag URL and DOI: [PERLU DATA: GitHub release v2.0 URL] [PERLU DATA: Zenodo DOI].'),
]
B = [
 ('B1', 'Clarify that augmentation validation is model-based, not human-verified; do not imply that all variants preserve sentiment.',
  'Sec. II-F and III-F now state that 90.0% (teacher) and 92.3% (gold-trained classifier) are prediction-consistency rates, not human '
  'verification of meaning; 21.4% of variants are identical to their source and inflate these rates. We added a human audit: n = 100 '
  'non-identical variants stratified by source class (34/33/33, seed 2026), two auditors blind to the source label. Both auditors judged 95 '
  'variants sentiment-preserving (95.0%, Wilson 95% CI [88.8, 97.8]); each auditor alone 96 (96.0% [90.2, 98.4]); observed agreement 96%, '
  'κ = 0.49 (prevalence effect). Failures: typos destroying one- or two-word reviews (“Bgus” → “bus”, “best” → “bet”) and deletion of a '
  'negation (“gak pernah ada respont” → “pernah adaa respont”). We state that about one variant in twenty does not preserve sentiment.',
  'Sec. II-F (last sentence); Sec. III-F; Sec. III-J(8); annotation/aug_audit_n100_auditorA/B.xlsx; results/r2/aug_audit_*; experiments/r2/r2_aug_human_audit.py',
  'No claim that all variants preserve sentiment; the audit covers 100 of 1,772 variants.'),
 ('B2', 'Acknowledge that the Hybrid proxy is an approximation, not an equivalent substitute; moderate the claim.',
  'Sec. III-E was rewritten. We explain why Jaccard 0.166 and 95.3% label agreement are compatible: J is normalised by the small union of '
  'last-round suspect sets (e.g., 5/29 in fold 0), agreement by all n = 354 reviews; 1 − agreement ≤ |C_p ∪ C_s|/n with each run changing '
  '~9% of reviews, and the last-round suspect set is transient. We then state that, with two folds of one repetition under natural noise, '
  'the proxy produced similar corrected labels and did not degrade the final model on these folds, but does not reproduce IndoBERT-FT’s '
  'error pattern; it is a computationally efficient approximation, not a substitute.',
  'Sec. III-E (paragraph after Table XII); Table XIII; Sec. III-J(8)',
  'No claim that the proxy accurately represents IndoBERT-FT errors; validity under synthetic noise and more folds untested.'),
 ('B3', 'Clearer description of adjudication; ensure the repository contains all materials to reproduce the experiments.',
  'New paragraph “Adjudication procedure” (Sec. II-D): the ordered decision rules, blinding (ratings, teacher labels, ADEL-Sent outputs), '
  'timing (after design freeze), and the risk that the single adjudicator is also the method designer. A sensitivity analysis re-scored '
  'all comparisons on the 388 agreed reviews and against each annotator alone: teacher macro-F1 0.726 vs 0.739, refined 0.781 vs 0.777, '
  'v2 − Silver-hard (Hybrid, natural) +1.0 / +1.5 / 0.0 vs +0.2 points, and none of 18 comparisons changed significance status. Future '
  'rounds will use two independent adjudicators; the adjudication log is released. Repository completeness: see A10.',
  'Sec. II-D (new paragraph); Sec. III-J(8); results/r2/adjudication_sensitivity.*; experiments/r2/r2_adjudication_sensitivity.py',
  'We do not claim the single-adjudicator risk is removed, only that conclusions are insensitive to the 55 adjudicated reviews.'),
]


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:fill'), hexcolor); tcPr.append(s)


def build():
    d = docx.Document()
    st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(10)
    sec = d.sections[0]; sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(sec, m, Cm(1.8))
    h = d.add_paragraph(); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = h.add_run('Response to Reviewers — Second Revision'); r.bold = True; r.font.size = Pt(14)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run('“ADEL-Sent: Error-Based Adaptive Learning for Robust Indonesian Sentiment Analysis Using IndoBERT’s Automatic Labelling”').italic = True
    d.add_paragraph('Dear Editor and Reviewers,')
    d.add_paragraph(
        'We thank both reviewers for their careful second reading. We addressed every point with new analyses where data allowed and with '
        'moderated claims where they did not. The new analyses are: class-wise metrics for all students (Table XI), an exact audit of label '
        'changes with gold-free safeguards (Table VIII), a joint ablation that resolves the roles of correction and weight attenuation, a '
        'sensitivity analysis of the single-adjudicator gold labels, and a separate follow-up on technical complaints. All are computed under '
        'the same nested protocol; gold labels of the outer training fold are never used by any method, and analyses defined after the '
        'frozen protocol are labelled as post-hoc diagnostics and kept out of the main tables (Table V). A cross-application check on a second app (BRImo) and a human audit of 100 augmentation '
        'variants were completed. Only the release tag/DOI and the editorial dates remain as placeholders. Revised text is highlighted in yellow in the marked manuscript; '
        'section, table and equation numbers below refer to the revised version (Tables VIII–XIII of the first revision are now IX–XV).')
    for title, items in [('Reviewer A', A), ('Reviewer B', B)]:
        q = d.add_paragraph(); q.add_run(title).bold = True
        t = d.add_table(rows=1, cols=5); t.style = 'Table Grid'; t.autofit = False
        W = [Cm(1.0), Cm(5.2), Cm(11.5), Cm(4.2), Cm(4.2)]
        for i, w in enumerate(W): t.columns[i].width = w
        for i, (c, s) in enumerate(zip(t.rows[0].cells, ['#', '(1) Comment (summary)', '(2) Response and concrete changes', '(3) Location', '(4) What we deliberately do not claim'])):
            c.text = ''; rr = c.paragraphs[0].add_run(s); rr.bold = True; rr.font.size = Pt(9); c.width = W[i]; shade(c, 'D9E2F3')
        for row in items:
            cells = t.add_row().cells
            for i, s in enumerate(row):
                cells[i].text = ''; rr = cells[i].paragraphs[0].add_run(s); rr.font.size = Pt(8.5); cells[i].width = W[i]
                if '[PERLU DATA' in s: rr.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        d.add_paragraph()
    q = d.add_paragraph(); q.add_run('Appendix A. Editorial and notation corrections (before → after)').bold = True
    D = json.load(open('out/diff_stage4.json'))
    t = d.add_table(rows=1, cols=3); t.style = 'Table Grid'; t.autofit = False
    for i, w in enumerate([Cm(5.0), Cm(10.5), Cm(10.6)]): t.columns[i].width = w
    for c, s in zip(t.rows[0].cells, ['Location', 'Before', 'After']):
        c.text = ''; rr = c.paragraphs[0].add_run(s); rr.bold = True; rr.font.size = Pt(9); shade(c, 'D9E2F3')
    for loc, b, a in D:
        cells = t.add_row().cells
        for k, (c, s) in enumerate(zip(cells, [loc, b, a.replace('*', '').replace('_{', '').replace('}', '')])):
            c.text = ''; rr = c.paragraphs[0].add_run(s); rr.font.size = Pt(8.5); c.width = [Cm(5.0), Cm(10.5), Cm(10.6)][k]
    d.add_paragraph()
    q = d.add_paragraph(); q.add_run('Appendix B. Items that require new data (not reported as results)').bold = True
    for s in ['GitHub release v2.0 URL and Zenodo DOI (Reviewer A10, Section II-K): [PERLU DATA].',
              'Manuscript received/revised/accepted/publication dates (front matter): to be completed by the editor.',
              'Optional: Jaccard of the cumulative sets of changed labels (proxy vs. IndoBERT-FT self-error) would require re-running '
              'exp_bert_self.py with label logging (≈ 1.3 h CPU per fold); not run, not claimed.']:
        d.add_paragraph(s, style='List Bullet')
    d.add_paragraph('Sincerely,\nThe authors')
    d.save('out/Response_to_Reviewers_R2.docx'); print('ok')

if __name__ == '__main__':
    build()
