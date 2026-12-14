"""Build JOIV revision-2 manuscript from JOIV-Revisi1.docx.
usage: python revise.py marked|clean"""
import sys, re, copy, json
import docx
from docx.oxml.ns import qn
import docxlib as L
from docxlib import replace_par, append_text, insert_par_after, para_text_replace, build_table, replace_in_runs
from eqs import put, eq7, eq8, eq9, eq10
import texts as T

MODE = sys.argv[1] if len(sys.argv) > 1 else 'marked'
L.MARK['on'] = MODE == 'marked'
d = docx.Document('R1.docx'); P = list(d.paragraphs); TB = list(d.tables); body = d.element.body
DIFF = []                                   # (location, before, after) for Stage-4 list


def rep(i, old, new, loc):
    ok = para_text_replace(P[i], old, new)
    assert ok, (i, old)
    DIFF.append((loc, old, new))


# ---------------------------------------------------------------- 1. renumber tables (new VIII and XI)
MAP = {'XIII': 'XV', 'XII': 'XIV', 'XI': 'XIII', 'X': 'XII', 'IX': 'X', 'VIII': 'IX'}
ROM = r'(XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)'
for p in P:
    full = ''.join(t.text or '' for t in p._p.iter(qn('w:t')))
    hits = [m_.group(0) for m_ in re.finditer(r'\b(Table|TABLE) ' + ROM + r'\b', full)]
    for h in hits:
        w, n = h.split(' ')
        if n in MAP: para_text_replace(p, h, f'{w} §{MAP[n]}§', mark=False)
    full = ''.join(t.text or '' for t in p._p.iter(qn('w:t')))
    while '§' in full:
        k = full.find('§'); j = full.find('§', k + 1); tok = full[k:j + 1]
        para_text_replace(p, tok, tok.strip('§'), mark=True); full = ''.join(t.text or '' for t in p._p.iter(qn('w:t')))
DIFF.append(('Tables', 'Tables VIII–XIII', 'renumbered IX–XV after inserting new Table VIII (label-change audit) and Table XI (class-wise metrics)'))

# ---------------------------------------------------------------- 2. metadata, equations, notation (Stage 4)
replace_par(P[11], T.META, rpr_from=0)
DIFF.append(('Front matter, manuscript dates', 'Manuscript received 15 Oct. 2020; revised 29 Jan. 2021; accepted 2 Feb. 2021. Date of publication 17 Feb. 2021.', T.META))
for i, f in [(64, eq7), (66, eq8), (67, eq9), (69, eq10)]: put(P[i], f())
DIFF.append(('Eq. (7)', 'y_i ← (1 − η) y_i + η (p_i ⊙ π_i)/(Σ_k p_ik π_ik), jika S_i = 1 (Indonesian "jika"; fraction rebuilt)', 'y_i ← (1 − η) y_i + η (p_i ⊙ π_i) / Σ_k p_ik π_ik ,  if S_i = 1'))
DIFF.append(('Eqs. (8)–(9)', '…, jika S_i = 0 / …, jika S_i = 1', '…, if S_i = 0 / …, if S_i = 1'))
DIFF.append(('Eq. (10)', 'ℒ(θ) = Σ_i w′_i (−Σ_k y_ik log p_θ(k ∨ x_i))) / Σ_i w′_i  (unbalanced brackets; "|" rendered as "∨")',
             'ℒ(θ) = Σ_i w′_i ( −Σ_k y_ik log p_θ(k ∣ x_i) ) / Σ_i w′_i'))
rep(190, 'supported by the Student’s p-value', 'supported by the student’s out-of-fold predicted probability *p*_{i}', 'Section III-J(5)')
rep(100, '(2×5-fold, Student’s TF-IDF)', '(2×5-fold, TF-IDF student)', 'Section II-H, paragraph after Table V reference')
rep(77, 'sampel', 'sample', 'Algorithm 1, line 4')
rep(89, 'To verify whether the augmentation preserves the labels, each variant is relabeled', 'To check whether model predictions are consistent between a source text and its variants (a model-based check, not a human verification of meaning), each variant is relabelled', 'Section II-F, last sentence')

# headings / cross-references
replace_par(P[103], 'I. Statistical Analysis', keep_runs=0); DIFF.append(('Heading II-I', 'I. Implementation', 'I. Statistical Analysis'))
replace_par(P[105], 'J. Implementation and Computational Cost', keep_runs=0); DIFF.append(('Heading II-J', 'J. Implementation and Reproducibility', 'J. Implementation and Computational Cost'))
replace_par(P[107], 'K. Data and Code Availability', keep_runs=0); DIFF.append(('Heading II-K', 'K. Implementation and Reproducibility (duplicate heading)', 'K. Data and Code Availability'))
replace_par(P[146], 'IndoBERT Fine-Tuning Student and Proxy Validity', keep_runs=0); DIFF.append(('Heading III-E', 'Student IndoBERT Fine-Tuning dan Validitas Proksi', 'IndoBERT Fine-Tuning Student and Proxy Validity'))
rep(22, 'A brief comparison of the mechanisms is presented in Section II-E.', 'The mechanisms are compared in Table III (Section II-E), and the conditions under which the design helps are discussed in Section III-J.', 'Introduction, novelty paragraph')

# ---------------------------------------------------------------- 3. table fixes
def cell_set(tb, r, c, text):
    p = tb.rows[r].cells[c].paragraphs[0]; replace_par(p, text, keep_runs=0)
t2 = TB[1]
for r, (case, rule) in enumerate(T.TABLE_II, start=1):
    cell_set(t2, r, 0, case); cell_set(t2, r, 1, rule)
DIFF.append(('Table II', 'Case/rule column in Indonesian (Positif, Negatif, Netral, Campuran, Tidak Jelas; rules in Indonesian)', 'English case names and rules; Indonesian review examples kept in quotation marks and italics'))
replace_in_runs(TB[2]._tbl, 'proksi', 'proxy'); DIFF.append(('Table III, last row', '1 student / proksi', '1 student / proxy'))
t5 = TB[4]
for row in list(t5.rows):
    if row.cells[0].text.strip() == 'Elongation':
        row._tr.getparent().remove(row._tr)
DIFF.append(('Table V', 'stray row "Elongation"', 'row deleted'))
for row in t5.rows:
    if row.cells[0].text.startswith('Macro-F1 score/Student'):
        replace_par(row.cells[0].paragraphs[0], 'Student macro-F1 / accuracy (Sections III-C–E)')
        DIFF.append(('Table V', 'Macro-F1 score/Student’s accuracy (Sections III-C–E)', 'Student macro-F1 / accuracy (Sections III-C–E)'))
    if row.cells[0].text.startswith('Gold-trained'):
        replace_par(row.cells[0].paragraphs[0], 'Gold-trained model (upper bound)', mark=False)
last = t5.rows[-1]._tr; newr = copy.deepcopy(last); last.addnext(newr)
from docx.table import _Row
nr = _Row(newr, t5)
replace_par(nr.cells[0].paragraphs[0], 'Revision-2 follow-ups: change audit, safeguards, technical-complaint signal, adjudication sensitivity (Sections III-B, III-C, III-I)')
replace_par(nr.cells[1].paragraphs[0], 'Post-evaluation; not part of the frozen protocol')
DIFF.append(('Table V', '–', 'new row for the revision-2 follow-up analyses (post-evaluation, outside the frozen protocol)'))
assert para_text_replace(P[126], 'AVERAGE ± SB 5 SEED', 'MEAN ± SD, 5 SEEDS')
DIFF.append(('Table VII title', 'LABEL QUALITY COMPARED TO GOLD STANDARD (AVERAGE ± SB 5 SEED)', 'LABEL QUALITY COMPARED TO GOLD STANDARD (MEAN ± SD, 5 SEEDS)'))
n = replace_in_runs(TB[8]._tbl, 'Alami', 'Natural'); assert n == 1
DIFF.append(('Table X (old IX), Hybrid block', 'Alami', 'Natural'))
t12 = TB[11]
for c in t12.rows[0].cells:
    if 'kyk' in c.text: replace_par(c.paragraphs[0], 'T (conf.)', bold=True)
for row in t12.rows[1:]:
    for c in row.cells:
        for tt in c._tc.iter(qn('w:t')):
            if tt.text and re.search(r'\bNet\b', tt.text): tt.text = re.sub(r'\bNet\b', 'Neu', tt.text)
para_text_replace(P[183], 'Pos/Net/Neg', 'Pos/Neu/Neg'); para_text_replace(P[183], 'teacher label (belief)', 'teacher label (confidence)')
DIFF.append(('Table XIV (old XII)', 'header "T (kyk.)"; class abbreviation "Net"; note "teacher label (belief)"', 'header "T (conf.)"; "Neu"; "teacher label (confidence)"'))
n = replace_in_runs(TB[12]._tbl, 'τ̂ dari confident joint', 'τ̂ from the confident joint')
if not n: n = replace_in_runs(TB[12]._tbl, 'dari', 'from')
DIFF.append(('Table XV (old XIII), Co-teaching row', 'τ̂ dari confident joint', 'τ̂ from the confident joint'))

# ---------------------------------------------------------------- 4. references
from docx.text.paragraph import Paragraph
ALLP = [Paragraph(p, d._body) for p in body.iter(qn('w:p'))]
k0 = max(i for i, p in enumerate(ALLP) if p.text.strip() == 'References')
for old, new in T.REF_FIX:
    ok = any(para_text_replace(p, old, new) for p in ALLP[k0:])
    DIFF.append(('References', old, new if ok else new + '  [NOT FOUND]'))

# ---------------------------------------------------------------- 5. content revisions (Stages 2-3)
replace_par(P[7], T.ABSTRACT, keep_runs=3)
DIFF.append(('Abstract', 'Ablation identified rating-conflict detection and weight attenuation as the most influential components.', 'Ablation showed that rating-conflict evidence drives the gains under random noise, whereas soft correction and weight attenuation are interchangeable … (full abstract revised)'))
anchor = insert_par_after(P[55]._p, P[55], T.ADJUDICATION)                    # B3
anchor = insert_par_after(P[96]._p, P[96], T.FAIRNESS)                         # A3
anchor = insert_par_after(P[104]._p, P[104], T.READING_GUIDE)                  # A8
append_text(P[106], ' ' + T.SCALING)                                           # A10
append_text(P[108], ' ' + T.REPO)                                              # A10 / B3

# Section III-B: audit + new Table VIII
cap_p, tit_p, note_p, tbl_tpl = P[137], P[138], P[139], TB[7]._tbl
def add_table(after_el, num, title, rows, widths, note, bold=()):
    a = insert_par_after(after_el, cap_p, f'TABLE {num}', align='center')
    b = insert_par_after(a, tit_p, title, align='center')
    t = build_table(tbl_tpl, rows, widths, bold_cells=bold, mark=L.MARK['on']); b.addnext(t)
    c = insert_par_after(t, note_p, note)
    return c
a = insert_par_after(P[127]._p, P[129], T.AUDIT)
add_table(a, 'VIII', 'AUDIT OF LABEL CHANGES MADE BY ADEL-SENT V2 AND GOLD-FREE SAFEGUARDS', T.AUDIT_TABLE, [1050, 600, 500, 580, 480, 560, 600, 590], T.AUDIT_NOTE)
# Section III-C: class-wise + new Table XI
a = insert_par_after(P[142]._p, P[129], T.CLASSWISE)
add_table(a, 'XI', 'CLASS-WISE PRECISION, RECALL AND F1 OF THE HYBRID STUDENT (MEAN OF 25 OUTER FOLDS)', T.CLASS_TABLE, [1060, 470, 570, 570, 570, 570, 570, 580], T.CLASS_NOTE)
# III-E proxy, III-F augmentation, III-G ablation
replace_par(P[151], T.PROXY); DIFF.append(('Section III-E, proxy paragraph', 'The proxy does not perfectly replicate IndoBERT-FT’s errors, but the correction decisions it generates are similar …', 'explains Jaccard 0.166 vs. 95.3% agreement (different denominators, bound 1 − agreement ≤ |C_p ∪ C_s|/n) and limits the claim to an approximation'))
replace_par(P[157], T.AUGMENT); DIFF.append(('Section III-F, augmentation validity', '“To verify whether the augmentation preserves the labels …” (implied semantic preservation)', 'model-based consistency, explicitly not human verification; human audit protocol n = 100 added'))
replace_par(P[163], T.ABLATION); DIFF.append(('Section III-G, ablation', '“… the damping of suspect weights in (9) is sufficient …”', 'correction and weight attenuation are interchangeable; removing both: −8.8 points (Hybrid, U20)'))
# III-I follow-up
insert_par_after(P[179]._p, P[129], T.TECH)
# Discussion and conclusion
rep(186, 'it performs significantly better than standard training when random noise is ≥ 20 per cent', 'it performs better than standard training under 30% random noise (CI excluding zero; at 20% noise only with the embedding student), although not after Holm correction', 'Section III-J(1)')
rep(130, 'all labelled methods perform significantly better than standard training', 'all noisy-label methods outperform standard training', 'Section III-C, second paragraph')
replace_par(P[189], ' ' + T.DISC4_FULL.split(':** ', 1)[1], keep_runs=1, rpr_from=1)
replace_par(P[192], ' ' + T.LIMITS_FULL.split(':** ', 1)[1], keep_runs=1, rpr_from=1)
assert replace_in_runs(P[192]._p, '7) Limitations:', '8) Limitations:') == 1
insert_par_after(P[191]._p, P[191], T.CROSSAPP, rpr_idx=1)
replace_par(P[194], T.CONCLUSION)
replace_par(P[195], T.FUTURE)
d.save(f'out/ADEL-Sent_JOIV_R2_{MODE}.docx')
if MODE == 'marked':
    json.dump(DIFF, open('out/diff_stage4.json', 'w'), indent=1, ensure_ascii=False)
print('saved', MODE)
