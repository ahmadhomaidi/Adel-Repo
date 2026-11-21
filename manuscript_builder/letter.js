// node letter.js letter.json out.docx  — response to reviewers (Indonesian)
const fs = require('fs');
const L = require('./lib');
const { D, FONT, runs, Paragraph, TextRun, AlignmentType } = L;
const items = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const P = (t, o = {}) => new Paragraph({ children: runs(t, { size: o.size || 21, bold: o.bold, italics: o.italics, color: o.color }), alignment: o.center ? AlignmentType.CENTER : AlignmentType.JUSTIFIED, spacing: { after: o.after ?? 120, before: o.before ?? 0 }, indent: o.indent ? { left: o.indent } : undefined,
  shading: o.shade ? { type: D.ShadingType.CLEAR, fill: o.shade, color: 'auto' } : undefined, border: o.border ? { left: { style: D.BorderStyle.SINGLE, size: 12, color: '8C8B86', space: 6 } } : undefined, keepNext: o.keepNext });
const ch = [
  P('**Tanggapan terhadap Komentar Reviewer**', { size: 28, center: true, after: 60 }),
  P('Naskah: “ADEL-Sent: Error-Based Adaptive Learning for Robust Indonesian Sentiment Analysis Using IndoBERT’s Automatic Labelling” — JOIV, keputusan: *Revisions Required*', { size: 20, center: true, after: 240 }),
  P('Yth. Editor dan Reviewer,'),
  P('Kami berterima kasih atas komentar yang sangat rinci dan konstruktif. Komentar-komentar tersebut mendorong kami untuk menjalankan ulang seluruh eksperimen dengan protokol yang lebih ketat, bukan sekadar menyunting teks. Ringkasan perubahan utama:'),
  P('1) Seluruh evaluasi student dijalankan ulang dengan validasi silang bersarang 5 ulangan × 5-fold; semua koreksi label, pembobotan, dan augmentasi hanya memakai fold latih (Gambar 2, Tabel V).', { indent: 300, after: 40 }),
  P('2) Pembanding baru: confident learning, co-teaching, DivideMix-lite, Silver-hard + penyeimbang kelas, dan model yang dilatih dengan label emas sebagai batas atas, termasuk untuk IndoBERT-FT.', { indent: 300, after: 40 }),
  P('3) Kondisi noise baru: negatif → netral, netral → negatif, dan noise bergantung fitur, dibandingkan dengan noise alami teacher.', { indent: 300, after: 40 }),
  P('4) Statistik baru: *corrected resampled t-test* per kondisi dengan CI 95%, ukuran efek, koreksi Holm, variasi antar-seed, dan model efek campuran; uji Wilcoxon atas 100 sel dihapus.', { indent: 300, after: 40 }),
  P('5) Ablasi pada tiga student (termasuk berbasis IndoBERT), isolasi komponen v2, sensitivitas prior rating dan hiperparameter, uji validitas proksi terhadap error IndoBERT-FT sendiri, uji pelestarian label augmentasi, dan tiga jenis perturbasi uji baru.', { indent: 300, after: 40 }),
  P('6) Algoritma 1, detail implementasi, pedoman anotasi, dan rilis kode/data/ADEL-Sent Studio untuk reproduksi.', { indent: 300, after: 120 }),
  P('Hasil baru mengubah sebagian kesimpulan kami. ADEL-Sent secara konsisten meningkatkan **kualitas label** tanpa label emas. Namun, sebagai metode pelatihan student, ADEL-Sent **setara** dengan metode label ber-noise mapan, unggul atas pelatihan standar hanya pada noise acak tinggi, dan tidak meningkatkan kinerja pada noise alami teacher. Abstrak, hasil, dan kesimpulan telah dimoderasi sesuai bukti tersebut. Di bawah ini kami menanggapi setiap komentar; rujukan bagian, tabel, dan gambar mengacu pada naskah revisi.', { after: 200 }),
];
let cur = '';
for (const it of items) {
  if (it.rv !== cur) { cur = it.rv; ch.push(P(`**Reviewer ${cur}**`, { size: 24, before: 200, after: 120, keepNext: true })); }
  ch.push(P(`**${it.rv}-${it.no}. Komentar:** *${it.comment}*`, { size: 20, shade: 'F2F2F2', after: 60, keepNext: true }));
  ch.push(P(`**Tanggapan:** ${it.response}`, { after: 40 }));
  ch.push(P(`**Perubahan pada naskah:** ${it.where}`, { size: 19, color: '444444', after: 200 }));
}
ch.push(P('Sekali lagi kami berterima kasih atas waktu dan masukan Editor dan Reviewer.', { before: 120 }));
ch.push(P('Hormat kami,'));
ch.push(P('[Nama penulis korespondensi]', { after: 0 }));
const doc = new D.Document({ styles: { default: { document: { run: { font: FONT, size: 21 } } } },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, right: 1134, bottom: 1134, left: 1134 } } }, children: ch }] });
D.Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[3], b); console.log('ok'); });
