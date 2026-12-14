# Cross-application generalisation protocol (Revision 2, Reviewer A1)

Status: **protocol only — no second-application result is reported in the manuscript.** All numbers for a second
application are marked `[PERLU DATA]` until the annotation below has been completed.

## 1. Target application and sampling
* One Indonesian Google Play application from a **different domain** (e.g. public-service, e-wallet, telehealth or
  e-learning app); not an Islamic-boarding-school or school-administration app.
* Collect public reviews with the official Google Play Console export (if the authors manage the app) or another
  source that complies with Google Play's terms; remove reviewer name, profile link, device and reply text.
* Keep reviews with ≥ 1 word of text. Draw **400 reviews** (acceptable range 300–500) by **stratified random sampling
  on star rating** with proportional allocation, but with at least 40 reviews in each of the 1–2★, 3★ and 4–5★ buckets,
  so that the neutral and negative classes have enough support (≥ ~45 per training fold, as in the original data).
  Fix the sampling seed (`random_state = 2026`) and publish the review IDs.
* Sample-size rationale: with 400 reviews and 5-fold CV, each test fold has 80 reviews; the original study (443) showed
  a fold-level macro-F1 SD of ≈ 0.065, so 400 reviews keep the corrected 95% CI half-width at ≈ ±0.06–0.07.

## 2. Annotation
* Two trained annotators, blind to star rating, teacher label and each other (template `annotation_template_crossapp.xlsx`).
* Same guideline as Table II of the manuscript (positive / negative incl. complaints phrased as questions / neutral /
  mixed → dominant clause / unclear → neutral + "unsure"), plus confidence (confident/unsure).
* Pilot: 30 reviews outside the sample, discussed, guideline frozen before the main round.
* Agreement: Cohen's κ overall and per class (one-vs-rest), observed agreement Po, bootstrap 95% CI (2,000 resamples).
  Acceptance threshold κ ≥ 0.61 (substantial); otherwise re-train annotators on the guideline and re-annotate.
* Adjudication: disagreements resolved by **two** adjudicators (first author + one author who did not annotate)
  who see the text and both labels but not the rating or teacher label; if they disagree, discussion until consensus;
  record the rule applied. Report how many gold labels followed A1, A2, or a third label.

## 3. Frozen pipeline (no tuning on the new application)
* Teacher: `mdhugol/indonesia-bert-sentiment-classification`; ADEL-Sent v2 with the hyper-parameters of Table XIII
  and the default rating prior; students TF-IDF+LR, IndoBERT embedding+LR, Hybrid; baselines as in Section II-G.
* Repeated stratified 5×5-fold CV (random_state 100–104), natural teacher noise (+ optionally U20).

## 4. Metrics and reporting
| Question | Metric | Unit / test |
|---|---|---|
| Is the gold standard reliable? | κ, per-class κ, Po, 95% CI | reviews |
| How noisy is the teacher on the new domain? | accuracy, macro-F1, κ, per-class P/R/F1 vs gold | reviews |
| Does gold-free refinement improve labels? | label accuracy, macro-F1, changed = fixed + broken + wrong→wrong | 5 seeds |
| Does the student improve? | macro-F1 + class-wise F1 on outer test folds | 25 folds; corrected resampled t-test, Holm over 4 comparisons |
| Does the dominant error type transfer? | confusion matrix teacher vs gold; error categories | reviews |

Success is pre-defined as: (i) label accuracy after refinement > teacher accuracy in all 5 seeds; (ii) the student-level
conclusions of the original study (parity with CL / Co-teaching / DivideMix-lite on natural noise) either replicate or
are reported as not replicating. Negative results are reported.

## 5. How to run
```bash
cd experiments
python r2/r2_crossapp.py --data ../crossapp/appB_annotated.csv --name appB --reps 0,1,2,3,4 --students emb,hybrid
```
Input columns: `review_id, text, star, gold_a1, gold_a2, gold_conf1, gold_conf2, label_gold`.
Outputs: `results/crossapp/appB/report.json` (κ, teacher quality, refinement), `nested_summary.csv`,
`nested_compare.csv`, `nested_folds.csv`.

## 6. Placeholders for the manuscript
* Application name / domain: [PERLU DATA]
* n reviews, class distribution: [PERLU DATA]
* κ (95% CI), per-class κ: [PERLU DATA]
* Teacher macro-F1, refined macro-F1, student macro-F1 per method: [PERLU DATA]
