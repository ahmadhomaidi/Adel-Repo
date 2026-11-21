// Conclusion, acknowledgment, appendix and references
const L = require('./lib');
module.exports = (R) => {
  const A = [L.h1('IV. Kesimpulan')];
  R.text.conclusion.forEach(t => A.push(L.body(t)));
  A.push(L.h1('Ucapan Terima Kasih'));
  A.push(L.body('Penulis mengucapkan terima kasih kepada dua anotator yang telah menyusun label emas dalam penelitian ini. [CATATAN PENULIS: sebutkan nama anotator bila mereka bukan penulis; bila anotator termasuk penulis, nyatakan hal tersebut di Bagian II-D. Tambahkan pemberi dana/institusi bila ada.]'));
  A.push(L.h1('Lampiran'));
  A.push(...L.tabTitle('XIII', 'Ringkasan konfigurasi eksperimen untuk reproduksi'));
  A.push(L.table([
    ['Komponen', 'Pengaturan'],
    ['Data', '443 ulasan; label emas 303/69/71; 5 ulangan × stratified 5-fold (random_state 100–104)'],
    ['Teacher', 'mdhugol/indonesia-bert-sentiment-classification, max_len 128'],
    ['ADEL-Sent', 'R=3, K=4, λ=0.5, τ=0.90, η=0.6, γ=1, n_aug=2, α=0.5, q=0.15, w_max=2'],
    ['TF-IDF + LR', 'kata 1–2 + karakter 2–5 (char_wb, min_df 2), sublinear tf, C=4'],
    ['Embedding + LR', 'indobert-base-p1 beku, mean pooling, max_len 128, C=1'],
    ['IndoBERT-FT', '3 epoch, AdamW 3e-5, wd 0.01, batch 16, warmup 10%, clip 1.0, max_len 64'],
    ['CL', 'OOF 4-fold, cleanlab prune_by_noise_rate'],
    ['Co-teaching', 'τ̂ dari confident joint; LR: 2 peer, 3 ronde; IndoBERT: 2 jaringan, ramp 1 epoch'],
    ['DivideMix-lite', '2 peer, 2 ronde, GMM 2 komponen, T=0.5, λ_u=1, tanpa MixUp'],
    ['Seed', 'metode 10·ulangan+fold; noise 1000·ulangan+fold; augmentasi 42'],
    ['Perangkat', `CPU 2 inti, tanpa GPU; Python ${R.env.python}, PyTorch ${R.env.torch}, Transformers ${R.env.transformers}`],
  ], [1300, 3660], { size: 13 }));
  A.push(L.h1('Daftar Pustaka'));
  A.push({ refs: true });
  return A;
};
