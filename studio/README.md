# ADEL-Sent Studio

Aplikasi Streamlit untuk menjalankan eksperimen **ADEL-Sent — Adaptive Error-Driven Learning for Robust Indonesian
Sentiment Analysis** langkah demi langkah, dari unggah dataset sampai hasil akhir.

## Cara menjalankan

**Windows (paling mudah):** klik ganda `jalankan_windows.bat`. Saat pertama kali dijalankan, skrip ini membuat virtual
environment dan memasang dependensi (±5–10 menit). Setelah itu browser terbuka di `http://localhost:8501`.

**Manual:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

Model IndoBERT diambil dari cache HuggingFace (`~/.cache/huggingface/hub`). Karena
`mdhugol/indonesia-bert-sentiment-classification` dan `indobenchmark/indobert-base-p1` sudah ada di komputer Anda,
aplikasi bisa berjalan offline. Model lain dapat diganti di sidebar → *Pengaturan model*, atau lewat variabel
lingkungan `ADEL_TEACHER` dan `ADEL_BASE`.

## Versi bahasa Inggris

Klik ganda `run_windows_en.bat` atau jalankan `streamlit run app_en.py`. Berkas `app_en.py` dihasilkan otomatis dari `app.py` oleh `python make_app_en.py`; jalankan ulang perintah ini setiap kali `app.py` diubah.

## Alur langkah

| Langkah | Isi |
|---|---|
| 1. Unggah dataset | CSV/Excel atau ekspor Google Play Console (baris rusak ber-quote diperbaiki otomatis); pilih kolom teks & rating. Ada tombol **dataset contoh**. |
| 2. Preprocessing | Normalisasi slang (kamus bisa diedit), emoji, huruf berulang, filter duplikat/panjang. |
| 3. Pelabelan IndoBERT | Label silver + keyakinan dari model IndoBERT penelitian sebelumnya; konsistensi dengan rating bintang (κ). |
| 4. Label referensi (opsional) | Lewati (protokol *silver-recovery*), anotasi sampel langsung di aplikasi, atau unggah berkas label. |
| 5. ADEL-Sent | Pilih student (TF-IDF / embedding IndoBERT / hybrid), versi v1/v2, hyperparameter; lihat dinamika per ronde dan label yang dikoreksi. |
| 6. Evaluasi | Cross-validation baseline vs ADEL-Sent pada beberapa tingkat noise label + teks terperturbasi, uji *corrected resampled t-test* (Nadeau & Bengio) per tingkat noise dengan CI 95%. |
| 7. Hasil akhir | (Opsional) fine-tune IndoBERT sebagai student final, coba prediksi, prediksi massal, unduh dataset/laporan/model. |

## Perkiraan waktu (CPU 2 inti, ±450 ulasan)

Pelabelan ±40 detik · embedding ±2 menit (sekali per sesi) · ADEL-Sent < 10 detik · evaluasi 30 model: TF-IDF ±1 menit,
hybrid ±8 menit · fine-tune IndoBERT ±5 menit per epoch.

## Struktur

```
app.py              antarmuka Streamlit (7 langkah)
adel/core.py        algoritma ADEL-Sent (v1 & v2), augmentasi & perturbasi teks informal
adel/students.py    student TF-IDF+LR, embedding+LR, hybrid
adel/models.py      teacher IndoBERT, embedder, IndoBERT fine-tune
adel/evaluate.py    cross-validation, injeksi noise, uji berpasangan
adel/prep.py        normalisasi teks & kamus slang
adel/io_utils.py    pembaca CSV/Excel/Play Console
contoh_data/        dataset contoh
```
