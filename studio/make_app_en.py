"""Generate app_en.py (English UI) from app.py by translating UI string literals.
Run after every change to app.py:  python make_app_en.py"""
import io, re, tokenize
from pathlib import Path

MAP = {
    'Positif': 'Positive', 'Netral': 'Neutral', 'Negatif': 'Negative',
    '1. Unggah dataset': '1. Upload dataset', '2. Preprocessing': '2. Preprocessing', '3. Pelabelan IndoBERT': '3. IndoBERT labelling',
    '4. Label referensi (opsional)': '4. Reference labels (optional)', '5. ADEL-Sent': '5. ADEL-Sent', '6. Evaluasi': '6. Evaluation', '7. Hasil akhir': '7. Final results',
    'Lanjut ke langkah berikutnya ▶': 'Continue to the next step ▶',
    'Jumlah': 'Count', 'Jumlah:Q': 'Count:Q', 'Jumlah ulasan': 'Number of reviews',
    'Memuat model teacher IndoBERT…': 'Loading the IndoBERT teacher model…', 'Memuat IndoBERT untuk embedding…': 'Loading IndoBERT for embeddings…',
    'Langkah': 'Steps', '⚙️ Pengaturan model': '⚙️ Model settings',
    'Teacher (pelabel) — ID HuggingFace / path lokal': 'Teacher (labeller) — HuggingFace ID / local path',
    'IndoBERT dasar (embedding & fine-tune)': 'Base IndoBERT (embedding & fine-tuning)',
    'Model diambil dari cache HuggingFace bila sudah ada (offline).': 'Models are loaded from the HuggingFace cache when available (offline).',
    '↺ Mulai ulang semua': '↺ Restart everything', 'Selesaikan langkah sebelumnya terlebih dahulu.': 'Please complete the previous step first.',
    '<p class="step-cap">Unggah CSV/Excel berisi ulasan. Format ekspor Google Play Console dikenali otomatis, ':
        '<p class="step-cap">Upload a CSV/Excel file of reviews. Google Play Console exports are detected automatically, ',
    'termasuk baris rusak yang seluruhnya dibungkus tanda kutip.</p>': 'including broken rows wrapped entirely in quotes.</p>',
    'Dataset ulasan': 'Review dataset', 'Pakai dataset contoh': 'Use sample dataset',
    'Ulasan Play Store aplikasi pesantren (1.029 baris)': 'Play Store reviews of a boarding-school app (1,029 rows)',
    'Baris': 'Rows', 'Kolom': 'Columns', 'Berkas': 'File', 'Kolom teks ulasan': 'Review text column', '(tidak ada)': '(none)',
    'Kolom rating bintang (opsional, dipakai sebagai sinyal kedua)': 'Star-rating column (optional, used as a second signal)',
    '{n_text} baris memiliki teks pada kolom **{tc}**.': '{n_text} rows contain text in column **{tc}**.',
    '<p class="step-cap">Pembersihan teks dan normalisasi bahasa informal (slang, singkatan, huruf berulang, emoji). ':
        '<p class="step-cap">Text cleaning and normalization of informal language (slang, abbreviations, repeated letters, emoji). ',
    'Teks asli tetap disimpan untuk IndoBERT; teks ternormalisasi dipakai student TF-IDF.</p>':
        'The original text is kept for IndoBERT; the normalized text is used by the TF-IDF student.</p>',
    'Hapus teks duplikat': 'Remove duplicate texts',
    'Ulasan pendek seperti "Mantap" wajar muncul berulang; biarkan bila ingin distribusi asli.':
        'Short reviews such as "Mantap" naturally repeat; keep them to preserve the original distribution.',
    'Minimal jumlah kata': 'Minimum number of words', 'Batasi jumlah baris (0 = semua)': 'Limit number of rows (0 = all)',
    'Berguna untuk uji cepat pada dataset besar.': 'Useful for quick tests on large datasets.',
    '📖 Kamus normalisasi slang ({len(SLANG)} entri) — bisa diedit': '📖 Slang normalization dictionary ({len(SLANG)} entries) — editable',
    'Jalankan preprocessing': 'Run preprocessing', 'Preprocessing selesai: {len(d)} ulasan siap diproses.': 'Preprocessing done: {len(d)} reviews ready.',
    'Baris awal': 'Initial rows', 'Berisi teks': 'With text', 'Siap diproses': 'Ready', 'Rata-rata kata': 'Mean words',
    'Teks asli': 'Original text', 'Teks ternormalisasi': 'Normalized text', 'Bintang': 'Stars',
    'Jumlah kata': 'Word count', 'Jumlah kata:Q': 'Word count:Q', 'Panjang ulasan (kata, dipotong di 60)': 'Review length (words, clipped at 60)', 'Ulasan': 'Reviews',
    '<p class="step-cap">Label otomatis (silver) diambil dari model IndoBERT hasil penelitian sebelumnya: ':
        '<p class="step-cap">Automatic (silver) labels come from an IndoBERT model from previous research: ',
    '<code>{S.teacher_name}</code>. Setiap ulasan mendapat probabilitas positif/netral/negatif dan tingkat keyakinan.</p>':
        '<code>{S.teacher_name}</code>. Each review receives positive/neutral/negative probabilities and a confidence score.</p>',
    'Jalankan pelabelan otomatis': 'Run automatic labelling', 'Memberi label…': 'Labelling…', 'Memberi label… {p:.0%}': 'Labelling… {p:.0%}',
    '{len(d)} ulasan dilabel dalam {time.time() - t0:.0f} detik.': '{len(d)} reviews labelled in {time.time() - t0:.0f} s.',
    'Distribusi label IndoBERT': 'IndoBERT label distribution', 'Keyakinan teacher per label': 'Teacher confidence per label',
    'Keyakinan (probabilitas maks.)': 'Confidence (max. probability)',
    '{low:.0%} ulasan berkeyakinan < 0,90 — kandidat utama pemeriksaan ADEL-Sent.': '{low:.0%} of reviews have confidence < 0.90 — prime candidates for ADEL-Sent checks.',
    'Konsistensi dengan rating bintang': 'Consistency with star ratings', 'Kesepakatan dengan bintang': 'Agreement with stars',
    'Bintang dipakai ADEL-Sent sebagai sinyal kedua yang lemah. Ulasan bintang 5 berisi keluhan dan ':
        'ADEL-Sent uses stars as a weak second signal. Five-star reviews containing complaints and ',
    'bintang 1 berisi pujian sama-sama umum.': 'one-star reviews containing praise are both common.',
    'Lihat data berlabel': 'View labelled data', '⬇️ Unduh label IndoBERT (CSV)': '⬇️ Download IndoBERT labels (CSV)',
    '<p class="step-cap">Label referensi (gold) hanya dipakai untuk <b>mengukur</b> kualitas, tidak untuk melatih. ':
        '<p class="step-cap">Reference (gold) labels are only used to <b>measure</b> quality, never for training. ',
    'Tanpa label referensi, evaluasi memakai protokol <i>silver-recovery</i>: noise disuntikkan ke label IndoBERT, ':
        'Without reference labels, evaluation uses the <i>silver-recovery</i> protocol: noise is injected into the IndoBERT labels ',
    'lalu diukur seberapa baik model memulihkannya.</p>': 'and we measure how well the model recovers them.</p>',
    'Sumber label referensi': 'Reference label source', 'Lewati (pakai silver-recovery)': 'Skip (use silver-recovery)',
    'Anotasi sampel di aplikasi': 'Annotate a sample in the app', 'Unggah berkas label': 'Upload a label file', 'Lewati': 'Skip', 'Anotasi': 'Annotate',
    'Gunakan protokol silver-recovery': 'Use the silver-recovery protocol', 'Protokol silver-recovery dipilih.': 'Silver-recovery protocol selected.',
    'Jumlah sampel untuk dianotasi': 'Number of samples to annotate', 'Teks': 'Text',
    'Isi kolom **Label** (Positif/Netral/Negatif). Label IndoBERT sengaja tidak ditampilkan agar anotasi tidak bias.':
        'Fill in the **Label** column (Positive/Neutral/Negative). IndoBERT labels are hidden on purpose to avoid biasing the annotation.',
    '{filled}/{len(ed)} teranotasi': '{filled}/{len(ed)} annotated', 'Simpan anotasi': 'Save annotations',
    '{int((r >= 0).sum())} label referensi disimpan.': '{int((r >= 0).sum())} reference labels saved.',
    'Berkas CSV dengan kolom teks yang sama persis dengan dataset dan kolom label ': 'A CSV file with a text column identical to the dataset and a label column ',
    '(positive/neutral/negative atau positif/netral/negatif atau P/U/N).': '(positive/neutral/negative, positif/netral/negatif or P/U/N).',
    'Berkas label referensi': 'Reference label file', 'Lembar': 'Sheet',
    'Untuk Template Anotasi ADEL-Sent, pilih lembar Label_Final.': 'For the ADEL-Sent annotation template, choose the Label_Final sheet.',
    'Kolom teks': 'Text column', 'Kolom label': 'Label column',
    '{(r >= 0).sum()} dari {len(d)} ulasan cocok dengan label referensi.': '{(r >= 0).sum()} of {len(d)} reviews matched a reference label.',
    'Gunakan label ini': 'Use these labels', '{int((r >= 0).sum())} label referensi dipakai.': '{int((r >= 0).sum())} reference labels in use.',
    'Evaluasi akan memakai protokol silver-recovery.': 'Evaluation will use the silver-recovery protocol.',
    'Ulasan berlabel referensi': 'Reviews with reference labels', 'Akurasi teacher': 'Teacher accuracy', 'Macro-F1 teacher': 'Teacher macro-F1',
    'Referensi': 'Reference',
    '<p class="step-cap">ADEL-Sent melatih student secara iteratif. Error out-of-fold dipakai untuk (1) memberi bobot ':
        '<p class="step-cap">ADEL-Sent trains a student iteratively. Out-of-fold errors are used to (1) up-weight ',
    'lebih pada sampel sulit-tapi-bersih, (2) mengoreksi label tersangka noise, dan (3) memperbanyak sampel yang ':
        'hard-but-clean samples, (2) correct suspected noisy labels, and (3) multiply samples that ',
    'masih salah dengan augmentasi bahasa informal.</p>': 'are still wrong with informal-language augmentation.</p>',
    'TF-IDF + LR (cepat)': 'TF-IDF + LR (fast)', 'Embedding IndoBERT + LR': 'Embedding (IndoBERT) + LR', 'Hybrid TF-IDF + Embedding': 'Hybrid TF-IDF + Embedding',
    'Embedding membutuhkan IndoBERT dasar; menghitung embedding memakan waktu ±1 menit per 500 ulasan di CPU.':
        'Embeddings need the base IndoBERT; computing them takes about 1 minute per 500 reviews on CPU.',
    'Versi': 'Version', 'v2 (disarankan)': 'v2 (recommended)',
    'v2: small-loss gate, bobot dibatasi, augmentasi hanya sampel tepercaya.': 'v2: small-loss gate, capped weights, augmentation of trusted samples only.',
    'Jumlah ronde': 'Rounds', 'Hyperparameter lanjutan': 'Advanced hyperparameters', 'τ keyakinan teacher': 'τ teacher confidence',
    'η kekuatan koreksi': 'η correction strength', 'Augmentasi per sampel': 'Augmentations per sample', 'Pakai prior bintang': 'Use star prior',
    'Koreksi label': 'Label correction', 'Reweighting adaptif': 'Adaptive reweighting',
    'Menghitung embedding IndoBERT…': 'Computing IndoBERT embeddings…', 'Menghitung embedding IndoBERT… {p:.0%}': 'Computing IndoBERT embeddings… {p:.0%}',
    'Embedding varian augmentasi… {p:.0%}': 'Embedding augmentation variants… {p:.0%}', 'Jalankan ADEL-Sent': 'Run ADEL-Sent', 'Ronde 1…': 'Round 1…',
    'Ronde {r + 1}/{R} selesai': 'Round {r + 1}/{R} done', 'Model final terlatih': 'Final model trained',
    "Selesai dalam {A['secs']:.0f} detik · {chg.sum()} label dikoreksi · {int(A['suspect'].sum())} ulasan ditandai tersangka noise.":
        "Done in {A['secs']:.0f} s · {chg.sum()} labels corrected · {int(A['suspect'].sum())} reviews flagged as noise suspects.",
    'Ronde': 'Round', 'Ronde:O': 'Round:O', 'Error OOF': 'OOF error', 'Tersangka': 'Suspects', 'Dikoreksi': 'Corrected',
    'Sumber augmentasi': 'Augmentation sources', 'Rata-rata error': 'Mean error', 'Ukuran': 'Measure', 'Ukuran:N': 'Measure:N',
    'Dinamika per ronde (ulasan)': 'Dynamics per round (reviews)', 'Sumber': 'Source', 'Sumber:N': 'Source:N',
    'Distribusi label: sebelum vs sesudah': 'Label distribution: before vs after',
    'Tersangka noise dikoreksi secara lunak tiap ronde; sumber augmentasi = ulasan salah-prediksi yang diperbanyak.':
        'Noise suspects are softly corrected each round; augmentation sources = mispredicted reviews that are multiplied.',
    'Riwayat per ronde': 'Per-round history', 'Transisi label': 'Label transitions', 'IndoBERT ↓ / ADEL-Sent →': 'IndoBERT ↓ / ADEL-Sent →',
    'Akurasi label vs referensi': 'Label accuracy vs reference',
    '{(accuracy_score(S.ref[m_], y_a) - accuracy_score(S.ref[m_], y_t)) * 100:+.1f} poin vs IndoBERT':
        '{(accuracy_score(S.ref[m_], y_a) - accuracy_score(S.ref[m_], y_t)) * 100:+.1f} pts vs IndoBERT',
    'Macro-F1 label vs referensi': 'Label macro-F1 vs reference', 'Ulasan yang labelnya dikoreksi': 'Reviews whose labels were corrected',
    'Keyakinan': 'Confidence', 'Keyakinan ADEL': 'ADEL confidence',
    'Tip: periksa daftar ini secara manual — inilah ulasan yang paling mungkin salah label.': 'Tip: check this list manually — these are the reviews most likely to be mislabelled.',
    '<p class="step-cap">Cross-validation: student dilatih hanya dengan label silver IndoBERT (ditambah noise sintetis), ':
        '<p class="step-cap">Cross-validation: the student is trained only on IndoBERT silver labels (plus synthetic noise), ',
    'lalu diuji terhadap <b>{"label referensi" if has_ref else "label silver (silver-recovery)"}</b>. ':
        'then tested against <b>{"reference labels" if has_ref else "silver labels (silver-recovery)"}</b>. ',
    'Uji robustness mencakup noise label pada data latih dan perturbasi teks uji (typo, hapus vokal, huruf kapital, elongasi).</p>':
        'Robustness tests cover training label noise and test-text perturbation (typos, vowel deletion, capitals, elongation).</p>',
    'Tanpa label referensi, noise 0% hanya mengukur kesepakatan dengan teacher. Perhatikan terutama baris noise > 0%.':
        'Without reference labels, 0% noise only measures agreement with the teacher. Focus on rows with noise > 0%.',
    'Noise label latih': 'Training label noise', 'Ulangan': 'Repeats', 'Uji juga pada teks terperturbasi': 'Also test on perturbed text',
    'Akan melatih {n_fit} model (masing-masing ADEL {cfg["rounds"]} ronde). ': 'Will train {n_fit} models (ADEL with {cfg["rounds"]} rounds each). ',
    'Perkiraan: ±{:.0f} menit di CPU.': 'Estimate: ~{:.0f} min on CPU.', 'Jalankan evaluasi': 'Run evaluation', 'Mulai…': 'Starting…',
    'Evaluasi selesai ({len(R)} hasil per fold).': 'Evaluation done ({len(R)} per-fold results).',
    "Protokol: **{E['protocol']}** · student: **{E['student']}**": "Protocol: **{E['protocol']}** · student: **{E['student']}**",
    'Noise label pada data latih': 'Training label noise', 'Std antar fold': 'Std across folds',
    'Garis putus': 'Dashed line', 'asli': 'original', 'terperturbasi': 'perturbed',
    'Teks uji asli': 'Original test text', 'Teks uji terperturbasi (typo/singkatan)': 'Perturbed test text (typos/abbreviations)',
    'Garis putus-putus = teacher IndoBERT zero-shot ({tv:.3f}). Garis vertikal tipis = ±1 std antar fold.':
        'Dashed line = IndoBERT teacher, zero-shot ({tv:.3f}). Thin vertical lines = ±1 std across folds.',
    'Rata-rata Δ macro-F1': 'Mean Δ macro-F1', 'ADEL menang': 'ADEL wins', "{t['wins']}/{t['n']} sel": "{t['wins']}/{t['n']} cells",
    'Uji berpasangan per sel (noise × jenis teks × fold). Sel tidak sepenuhnya independen; nilai p bersifat indikatif.':
        'Paired test per cell (noise × text type × fold). Cells are not fully independent; p-values are indicative.',
    '⬇️ Unduh hasil per fold (CSV)': '⬇️ Download per-fold results (CSV)',
    '<p class="step-cap">Model akhir ADEL-Sent siap dipakai. Anda bisa melatih ulang student final dengan IndoBERT ':
        '<p class="step-cap">The final ADEL-Sent model is ready. You can retrain the final student with IndoBERT ',
    'fine-tune (lebih akurat pada teks informal, tetapi lambat di CPU), mencoba prediksi, dan mengunduh semua hasil.</p>':
        'fine-tuning (more accurate on informal text, but slow on CPU), try predictions, and download all results.</p>',
    '🔁 Latih ulang student final dengan IndoBERT fine-tune (opsional)': '🔁 Retrain the final student with IndoBERT fine-tuning (optional)',
    'Panjang token maks.': 'Max. token length',
    'Perkiraan: ±{len(d) * ep / 355 * 1.5:.0f} menit di CPU 2 inti (lebih cepat dengan GPU).': 'Estimate: ~{len(d) * ep / 355 * 1.5:.0f} min on a 2-core CPU (faster with a GPU).',
    'Latih IndoBERT fine-tune': 'Fine-tune IndoBERT', 'Model final diganti ke IndoBERT fine-tune.': 'Final model switched to fine-tuned IndoBERT.',
    "**Model final aktif:** ADEL-Sent v{A['cfg']['version']} · student {fm['kind']}": "**Active final model:** ADEL-Sent v{A['cfg']['version']} · student {fm['kind']}",
    'Coba prediksi': 'Try a prediction', 'Tulis ulasan (satu per baris)': 'Write reviews (one per line)',
    'Prediksi massal': 'Batch prediction', 'Unggah CSV/Excel baru untuk dilabel dengan model final': 'Upload a new CSV/Excel file to label with the final model',
    'Label berkas ini': 'Label this file', '⬇️ Unduh hasil prediksi': '⬇️ Download predictions', 'Unduh hasil akhir': 'Download final results',
    '# Laporan ADEL-Sent\\n': '# ADEL-Sent report\\n', "- Berkas: {summary['berkas']} ({len(d)} ulasan)": "- File: {summary['berkas']} ({len(d)} reviews)",
    "- ADEL-Sent v{A['cfg']['version']}, student {A['cfg']['student']}, {A['cfg']['rounds']} ronde": "- ADEL-Sent v{A['cfg']['version']}, student {A['cfg']['student']}, {A['cfg']['rounds']} rounds",
    "- Label dikoreksi: {summary['label_dikoreksi']}": "- Labels corrected: {summary['label_dikoreksi']}", '## Distribusi label': '## Label distribution',
    "## Evaluasi ({ev['protocol']})": "## Evaluation ({ev['protocol']})",
    "Δ macro-F1 rata-rata {t['mean_delta']:+.3f}, menang {t['wins']}/{t['n']}, p (corrected resampled t) = {t['p']:.4f}, CI95 [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}]": "Mean Δ macro-F1 {t['mean_delta']:+.3f}, wins {t['wins']}/{t['n']}, p (corrected resampled t) = {t['p']:.4f}, CI95 [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}]",
    '⬇️ Dataset berlabel (CSV)': '⬇️ Labelled dataset (CSV)', '⬇️ Ringkasan (JSON)': '⬇️ Summary (JSON)', '⬇️ Laporan (Markdown)': '⬇️ Report (Markdown)',
    'Siapkan model IndoBERT (zip)': 'Prepare IndoBERT model (zip)', '⬇️ Unduh model IndoBERT': '⬇️ Download IndoBERT model',
    'Model embedding dipakai langsung di aplikasi (bergantung pada IndoBERT).': 'Embedding models are used directly in the app (they depend on IndoBERT).',
}

src = Path(__file__).with_name('app.py').read_text(encoding='utf-8')
out, used = [], set()
toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
lines = src.splitlines(keepends=True)
offs = [0]
for ln in lines: offs.append(offs[-1] + len(ln))
edits = []
for t in toks:
    if t.type != tokenize.STRING: continue
    m = re.match(r'^([rbfRBF]*)("""|\'\'\'|"|\')(.*)\2$', t.string, re.S)
    if not m: continue
    pre, q, body = m.groups()
    if body in MAP:
        used.add(body)
        new = MAP[body]
        assert q not in new or len(q) == 3, (body, new)
        start = offs[t.start[0] - 1] + t.start[1]; end = offs[t.end[0] - 1] + t.end[1]
        edits.append((start, end, f'{pre}{q}{new}{q}'))
for s, e, r in sorted(edits, reverse=True):
    src = src[:s] + r + src[e:]
src = src.replace("from adel.evaluate import run_cv, paired_test, C2I",
                  "import adel.evaluate as _ev\n_ev.LANG = 'en'\nfrom adel.evaluate import run_cv, paired_test, C2I", 1)
src = src.replace("f'{len(df):,}'.replace(',', '.')", "f'{len(df):,}'")
src = src.replace("st.set_page_config(page_title='ADEL-Sent Studio'", "st.set_page_config(page_title='ADEL-Sent Studio (EN)'", 1)
Path(__file__).with_name('app_en.py').write_text('# AUTO-GENERATED by make_app_en.py from app.py — do not edit by hand.\n' + src, encoding='utf-8')
missing = sorted(set(MAP) - used)
print(f'{len(edits)} string literals translated; unused keys: {missing}')
