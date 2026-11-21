// Section III: Results and Discussion (all prose and numbers come from results.json built by make_text.py)
const L = require('./lib');
const b = L.body;
module.exports = (R) => {
  const A = []; const P = k => (R.res[k] || []).forEach(t => A.push(b(t)));
  const W = (file, cap, w = 620) => A.push({ wide: [L.image(R.fig(file), w), L.caption(cap)] });
  const N = (file, cap, w = 320) => { A.push(L.image(R.fig(file), w)); A.push(L.caption(cap)); };
  A.push(L.h1('III. Hasil dan Pembahasan'));
  A.push(L.h2('A. Kualitas Label Otomatis IndoBERT'));
  P('teacher');
  N('fig4_teacher.png', 'Gambar 4. Hasil pelabelan otomatis: (a) distribusi label emas, teacher IndoBERT, dan rating bintang; (b) keyakinan teacher untuk label yang benar dan salah terhadap label emas.');
  A.push(...L.tabTitle('VI', 'Kinerja label teacher IndoBERT terhadap label emas'));
  A.push(L.table(R.tables.teacher, [1700, 1080, 1080, 1100]));
  A.push(L.tabNote(''));
  N('fig5_confusion.png', 'Gambar 5. Matriks konfusi: (a) Anotator 1 terhadap Anotator 2; (b) label emas terhadap label teacher IndoBERT.');
  A.push(L.h2('B. Kualitas Label setelah Penyempurnaan (Tanpa Label Emas)'));
  P('refine');
  N('fig6_adel.png', 'Gambar 6. Proses ADEL-Sent pada seluruh data (lima *seed*): (a) jumlah tersangka noise per ronde (rata-rata ± simpangan baku); (b) rata-rata label yang diperbaiki dan dirusak terhadap label emas.');
  A.push(...L.tabTitle('VII', 'Kualitas label terhadap label emas (rata-rata ± SB 5 seed)'));
  A.push(L.table(R.tables.labelq, [1150, 820, 820, 520, 640, 1010], { size: 13 }));
  A.push(L.tabNote('Label dihasilkan tanpa label emas; label emas hanya dipakai untuk penilaian. Kolom terakhir: rata-rata label yang diubah (diperbaiki/dirusak).'));
  A.push(L.h2('C. Kinerja Student dan Perbandingan dengan Metode Lain'));
  P('main');
  W('fig7_main.png', 'Gambar 7. Macro-F1 student terhadap label emas pada tujuh kondisi label latih (rata-rata 25 fold luar, garis vertikal = CI 95% *corrected resampled t*). Garis titik: student yang dilatih dengan label emas; garis putus-putus: teacher *zero-shot*.', 600);
  A.push(...L.tabTitle('VIII', 'Macro-F1 student Hybrid (rata-rata 5×5-fold) terhadap label emas'));
  A.push(L.table(R.tables.main, [1120, 550, 550, 550, 550, 550, 550, 540], { size: 13 }));
  A.push(L.tabNote('N→Ne: negatif → netral 40%; Ne→N: netral → negatif 40%; FD20: bergantung fitur 20%. Cetak tebal: tertinggi per kolom. † Batas atas, dilatih dengan label emas fold latih. CI 95% seluruh sel pada Gambar 7 dan repositori.'));
  A.push(...L.tabTitle('IX', 'Selisih macro-F1 ADEL-Sent v2 terhadap pembanding (poin, CI 95% terkoreksi)'));
  A.push(L.table(R.tables.cmp, [800, 560, 900, 900, 900, 900], { size: 12 }));
  A.push(L.tabNote('Selisih positif berarti ADEL-Sent v2 lebih baik. Cetak tebal: CI tidak memuat nol (*corrected resampled t-test*, *J* = 25 fold luar). *p*, *d*_{z}, dan nilai Holm tersedia di repositori.'));
  A.push(L.h2('D. Noise Terstruktur, Noise Bergantung Fitur, dan Noise Alami'));
  P('structured');
  A.push(L.h2('E. Student IndoBERT Fine-Tuning dan Validitas Proksi'));
  P('bert');
  if (R.tables.bert) { A.push(...L.tabTitle('X', 'Macro-F1 student IndoBERT-FT terhadap label emas')); A.push(L.table(R.tables.bert, [1250, 1350, 950, 800, 610], { size: 13 }));
    A.push(L.tabNote('Rata-rata [CI 95%] atas fold luar (*J*). Teks terperturbasi: perturbasi *typo* yang sama dengan submisi sebelumnya. Kondisi U20 hanya tersedia untuk model pada submisi sebelumnya (ulangan pertama). † Batas atas, dilatih dengan label emas.')); }
  P('proxy');
  if (R.tables.proxy) { A.push(...L.tabTitle('XI', 'Error proksi Hybrid vs error IndoBERT-FT sendiri (ADEL-Sent v2)')); A.push(L.table(R.tables.proxy, [450, 800, 650, 800, 1130, 1130], { size: 12 }));
    A.push(L.tabNote('OOF r1: prediksi *out-of-fold* ronde pertama. Akurasi label: label latih terkoreksi terhadap label emas (diagnostik pasca-evaluasi).')); }
  A.push(L.h2('F. Robustness terhadap Teks Informal dan Validitas Augmentasi'));
  P('robust');
  W('fig8_robust.png', 'Gambar 8. Perubahan macro-F1 akibat empat jenis perturbasi teks uji (label silver asli, rata-rata 25 fold luar). Nilai negatif berarti kinerja turun.', 600);
  A.push(L.h2('G. Ablasi dan Kontribusi Komponen v2'));
  P('ablation');
  W('fig9_ablation.png', 'Gambar 9. Ablasi komponen pada tiga student dan tiga kondisi label (selisih macro-F1 terhadap ADEL-Sent v2 penuh, rata-rata 25 fold luar). Baris bawah garis tebal mengisolasi tiga komponen v2 dengan menambahkannya satu per satu ke v1.', 600);
  A.push(L.h2('H. Sensitivitas Prior Rating dan Hiperparameter'));
  P('sensitivity');
  W('fig10_sensitivity.png', 'Gambar 10. (a) Sensitivitas terhadap konfigurasi prior rating; (b) sensitivitas hiperparameter satu per satu (student embedding). Simbol penuh: macro-F1 terhadap label emas; simbol kosong: kriteria dev tanpa label emas.', 600);
  A.push(L.h2('I. Analisis Kesalahan: Keluhan Teknis yang Dilabel Netral'));
  P('errors');
  if (R.tables.errors) { A.push({ wide: [...L.tabTitle('XII', 'Contoh prediksi benar dan salah (student Hybrid, noise alami, suara mayoritas 5 ulangan)'), L.table(R.tables.errors, [4300, 420, 650, 900, 900, 900, 1100], { size: 13 }),
    L.tabNote('★: rating; T: label teacher (keyakinan); SH: Silver-hard; v2: ADEL-Sent v2; GT: Gold-trained. Pos/Net/Neg = positif/netral/negatif. ✓/✗: benar/salah terhadap label emas.')] }); }
  A.push(L.h2('J. Pembahasan'));
  (R.res.discussion || []).forEach(([h, t]) => A.push(L.h3(h, t)));
  return A;
};
