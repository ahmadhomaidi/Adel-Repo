# ADEL-Sent — Adaptive Error-Driven Learning for Robust Indonesian Sentiment Analysis

Code, data and annotation material for the article *"ADEL-Sent: Error-Based Adaptive Learning for Robust Indonesian
Sentiment Analysis Using IndoBERT's Automatic Labelling"* (JOIV, under revision), together with **ADEL-Sent Studio**, a
Streamlit application that runs the whole workflow step by step.

> Ringkasan (ID): repositori ini berisi kode eksperimen, dataset teranonimkan beserta label dua anotator dan label emas,
> pedoman anotasi, leksikon augmentasi/perturbasi, hasil mentah per fold, serta aplikasi ADEL-Sent Studio.

## Contents

| Folder | Content |
|---|---|
| `experiments/` | Revision-R1 experiment code (nested 5×5-fold CV, baselines, ablation, sensitivity, IndoBERT-FT, statistics, figures) |
| `data/` | `adel_sent_dataset_gold.csv`: 443 anonymised reviews with star rating, IndoBERT teacher probabilities, both annotators' labels and confidence, adjudicated gold label |
| `annotation/` | Annotation guideline + worksheet template (Indonesian), adjudication rules |
| `lexicons/` | Training-augmentation slang lexicon and the test-perturbation lexicons (emoji, code-mixing, regional) |
| `results/` | Raw per-fold results (CSV), summaries, `results_raw.json` |
| `studio/` | ADEL-Sent Studio (Streamlit) with its own README |

## Reproducing the article

Requirements: Python ≥ 3.10, CPU is sufficient (all results were produced on a 2-core CPU without GPU).

```bash
pip install -r experiments/requirements.txt
# models (downloaded automatically from HuggingFace, or place local copies and edit MODEL_DIR in experiments/paths.py)
#   teacher : mdhugol/indonesia-bert-sentiment-classification
#   student : indobenchmark/indobert-base-p1
cd experiments
python data.py                                    # builds the embedding cache (≈3–4 min)
python exp_main.py emb    0,1,2,3,4 none,U10,U20,U30,N2U40,U2N40,FD20 all
python exp_main.py tfidf  0,1,2,3,4 none,U10,U20,U30,N2U40,U2N40,FD20 all
python exp_main.py hybrid 0,1,2,3,4 none,U10,U20,U30,N2U40,U2N40,FD20 all
python exp_ablate.py emb    0,1,2,3,4 none,U20,N2U40 all
python exp_ablate.py tfidf  0,1,2,3,4 none,U20,N2U40 ablation
python exp_ablate.py hybrid 0,1,2,3,4 none,U20,N2U40 ablation+prior
python refine_full.py                             # gold-free label refinement on all reviews
python analysis_aug.py                            # augmentation / perturbation label preservation
python exp_bert.py 0 none Gold-trained,CL,Co-teaching    # IndoBERT fine-tuning (slow on CPU)
python exp_bert.py 1 none Silver-hard,Gold-trained,"ADEL-Sent v2"
python exp_bert_self.py 0 0,1 none                # proxy vs. self-generated OOF errors
python summarize_all.py && python figs/make_figs_v4.py
```

Condition codes: `none` = natural teacher labels, `U10/U20/U30` = uniform flips, `N2U40` = 40 % of negative silver
labels → neutral, `U2N40` = 40 % neutral → negative, `FD20` = 20 % least-confident labels → teacher's second class.

### Where gold labels are used

| Step | Gold labels? |
|---|---|
| v2 design, hyper-parameters, default rating prior | **No** (silver-recovery development protocol) |
| label correction, weights, augmentation, suspect detection | **No** (outer training fold only) |
| `refine_full.py` label refinement | **No**; scored against gold afterwards |
| macro-F1 / accuracy of students | Yes, outer **test** fold only |
| `Gold-trained` upper bound | Yes, training fold (reference model) |

### Seeds
Outer splits `StratifiedKFold(5, shuffle=True, random_state=100+rep)`; method seed `10*rep+fold`; synthetic noise
`np.random.default_rng(1000*rep+fold)`; augmentation pool `random.Random(42)`; test perturbations
`random.Random(7919*i+j)` per review *i* and operator *j*.

## Revision 2 (JOIV second-round review)

All revision-2 analyses live in `experiments/r2/`, `results/r2/` and `crossapp/`. They reuse the frozen protocol
(`adel_core.py` is unchanged); analyses defined after the protocol was frozen are post-hoc diagnostics.

| Script (run from `experiments/`) | Reviewer point | Output (`results/r2/`) |
|---|---|---|
| `python r2/r2_perclass.py` | A5 class-wise P/R/F1 + corrected CI, Holm | `perclass_summary.csv`, `perclass_compare.csv`, `perclass_folds.csv` |
| `python r2/r2_audit_changes.py` | A6 changed = fixed + broken + wrong→wrong; gold-free safeguards | `audit_changes_items.csv`, `audit_mitigation_*.csv`, `audit_profile.json` |
| `python r2/r2_nested.py <emb/hybrid> 0,1,2,3,4 none,U20,U30,FD20 all` then `python r2/r2_summarize.py` | A6 safeguards, A9 joint ablation (−correction −reweighting), A7 technical signal (nested) | `nested_*_r01234.csv`, `nested_summary.csv` |
| `python r2/r2_techcomplaint.py` | A7 follow-up study (separate from frozen protocol) | `tech_followup.json`, `tech_refine_seeds.csv` |
| `python r2/r2_adjudication_sensitivity.py` | B3 agreed-only / annotator-1 / annotator-2 references | `adjudication_sensitivity.*` |
| `python r2/r2_aug_human_audit.py sample` / `score A.xlsx B.xlsx` | B1 human audit of 100 augmentation variants | `annotation/aug_audit_n100.xlsx` (+ `_key.csv`) |
| `python r2/r2_crossapp.py --data new_app.csv --name appB` | A1 cross-application protocol (`crossapp/protocol_crossapp.md`) | `results/crossapp/appB/` |
| `python r2/r2_check_equiv.py` | check that `adel_r2.ADELSentR2` without options equals `adel_core.ADELSent` | – |

**Exact reproduction.** `experiments/emb_cache_r2.npz` (+ `emb_cache_r2_texts.json`) holds the frozen IndoBERT
mean-pooled embeddings used for revision 2; `data.py` loads it automatically when no `emb_cache.pkl` exists. Re-computing
the embeddings with other library versions changes them at floating-point level, which leaves natural-noise results
unchanged but can shift synthetic-noise means by up to ~0.7 macro-F1 points; for that reason every revision-2 comparison
is paired with a v2 run from the same session.

**Cross-application check (A1):** BRImo (mobile banking), 400 reviews, two annotators + two adjudicators:
`crossapp/brimo_annotated.csv` (labels, star rating, teacher probabilities), `crossapp/brimo_annotation_workbook.xlsx`,
results in `results/crossapp/brimo/` (main run, with ratings) and `results/crossapp/brimo_norating/` (supplementary run
without ratings, made before the ratings were available). Reproduce with
`python r2/r2_crossapp.py --data ../crossapp/brimo_annotated.csv --name brimo --students emb,hybrid`.

**Human augmentation audit (B1):** two auditors on 100 variants (`annotation/aug_audit_n100_auditorA.xlsx`,
`..._auditorB.xlsx`); score with `python r2/r2_aug_human_audit.py score ../annotation/aug_audit_n100_auditorA.xlsx
../annotation/aug_audit_n100_auditorB.xlsx` → `results/r2/aug_audit_result.json`, `aug_audit_nonpreserved.csv`.

## Hyper-parameters (fixed a priori)

`R=3, K=4, λ=0.5, τ=0.90, η=0.6, γ=1, n_aug=2, α=0.5, q=0.15, w_max=2`; rating prior (pos, neu, neg):
4–5★ (.70,.20,.10), 3★ (.25,.50,.25), 1–2★ (.10,.30,.60).
IndoBERT-FT: 3 epochs, AdamW lr 3e-5, weight decay 0.01, batch 16, linear warm-up 10 %, grad-clip 1.0, max length 64.

## ADEL-Sent Studio

See `studio/README.md`. Windows: double-click `jalankan_windows.bat` (Indonesian UI) or `run_windows_en.bat` (English UI);
otherwise `pip install -r requirements.txt && streamlit run app.py`. Seven steps: upload → preprocessing → IndoBERT
labelling → optional gold labels (in-app annotation or template upload) → ADEL-Sent → evaluation → final model & export.

## Data statement

Reviews are public Google Play reviews of an Islamic boarding-school administration app (May 2021 – Sep 2026).
Reviewer names, profile links and device metadata were removed. Annotators: two trained final-year Information
Technology undergraduates, native Indonesian speakers, blind to star ratings and teacher labels; disagreements (55/443)
adjudicated by the first author following the same guideline.

## License & citation

Code: MIT. Data and annotations: CC BY 4.0. Please cite the article (citation will be added after publication).
