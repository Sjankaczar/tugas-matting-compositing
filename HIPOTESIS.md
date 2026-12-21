# HIPOTESIS — Tugas CPMK 4 (Track M), NRP 5054241025

> **Berkas ini WAJIB di-commit SEBELUM eksperimen dijalankan.**
> Isi sendiri. Jangan mengisi setelah melihat hasil.
> Tanggal commit pertama: ____-__-__ __:__ (isi manual, cek dengan `git log -- HIPOTESIS.md`)
>
> Aturan tugas: AI tidak boleh menulis hipotesis, analisis kasus gagal, maupun
> perbandingan hipotesis vs hasil. Bagian yang ditandai `[...]` harus kamu tulis
> dengan bahasamu sendiri.

---

## 0. Konteks singkat

Pipeline yang dievaluasi (lihat `README.md`):

| Tahap | Metode | File |
|---|---|---|
| Alpha matte | closed-form matting (Levin 2008), trimap buatan sendiri | `src/matting.py`, `src/trimap.py` |
| Baseline compositing | alpha blending + feathering | `src/blending.py` |
| Harmonization | pencocokan mean & std per kanal Lab | `src/harmonize.py` |
| Compositing kedua | Poisson `cv2.MIXED_CLONE` | `src/blending.py` |
| Metrik | SAD/MSE alpha, PSNR/SSIM/LPIPS, ΔLab, waktu | `src/metrics.py` |

Data: 10 foto sendiri, terdiri dari objek bertepi halus (rambut/bulu/kain/daun),
pasangan foreground–background dengan perbedaan pencahayaan nyata, dan foto acuan
objek di lokasi target.

---

## 1. Hipotesis utama

Tulis **satu kalimat yang bisa salah**. Bukan "saya akan membuat compositing bagus",
tapi klaim yang punya arah perbandingan.

**H1.** [Tulis di sini: komponen mana yang memberi perbaikan terbesar terhadap
kualitas compositing, dan pada kondisi apa. Contoh bentuk: "Harmonization Lab
menurunkan ΔLab lebih besar daripada pengaruh pemilihan blending terhadap PSNR."]

**Alasan teoritis (kenapa kamu menduga begitu):**
[Tulis 2–3 kalimat. Rujuk mekanisme, bukan perasaan: apa yang diubah komponen itu
pada piksel, dan mengapa itu mengurangi ketidakcocokan.]

**Cara menguji:** bandingkan `feather` vs `feather_harm` vs `poisson_harm` pada
`outputs/tables/metrics_summary.csv` dan `lab_stats.csv`.

**Apa yang akan membuktikan H1 salah:**
[Sebutkan arah hasil yang akan membuatmu membuang H1. Contoh: "kalau ΔLab tidak
turun setelah harmonization, atau kalau PSNR_mask justru turun konsisten di semua
pasangan."]

---

## 2. Hipotesis sekunder (pilih minimal 3, isi sendiri)

### H2 — Pengaruh lebar unknown band trimap
**Klaim:** [mis. SAD turun dari band kecil ke sedang, lalu tidak membaik (atau
memburuk) pada band sangat lebar.]
**Mekanisme:** [apa yang terjadi pada jumlah piksel unknown dan pada solver linear]
**Uji:** `outputs/tables/ablation_band_*.csv`, nilai `[3, 7, 15, 31]`
**Falsifikasi:** [...]

### H3 — Pengaruh sigma feathering
**Klaim:** [mis. ada nilai optimal; terlalu besar menurunkan SSIM_mask]
**Mekanisme:** [hubungan sigma blur dengan lebar tepi dan detail frekuensi tinggi]
**Uji:** `outputs/tables/ablation_feather_*.csv`, nilai `[0, 1, 2, 4, 8]`
**Falsifikasi:** [...]

### H4 — Kekuatan harmonization dan "peleburan" objek
**Klaim:** [mis. strength 1.0 menurunkan ΔLab paling besar tetapi juga menurunkan
kontras internal objek, sehingga tidak selalu menang PSNR/SSIM.]
**Mekanisme:** [mean+std matching menggeser albedo objek ke arah iluminasi background]
**Uji:** `outputs/tables/ablation_harmonize_*.csv`, nilai `[0, 0.25, 0.5, 0.75, 1.0]`
**Falsifikasi:** [...]

### H5 — Poisson vs alpha blending
**Klaim:** [mis. Poisson MIXED lebih baik secara persepsi di sambungan tepi, tetapi
tidak selalu lebih tinggi PSNR karena warna dasar objek bergeser.]
**Mekanisme:** [persamaan Poisson membatasi gradien, bukan nilai absolut (DC)]
**Uji:** `metrics_summary.csv` (PSNR/SSIM/LPIPS) + penilaian responden
**Falsifikasi:** [...]

### H6 — Kondisi sulit (opsional)
**Klaim:** [mis. penurunan performa terbesar terjadi pada objek dengan tepi halus +
background bertekstur, bukan pada objek keras dengan beda pencahayaan.]
**Uji:** [bandingkan per pasangan di `metrics_per_pair.csv`]

---

## 3. Prediksi kuantitatif (isi angka sebelum eksperimen)

Isi perkiraanmu. Nanti akan dibandingkan; **jangan diubah setelah melihat hasil**.
Kalau kamu mengubah, catat tanggal + alasan di `LOGBOOK.md` (itu jujur, bukan curang).

| # | Metrik | Prediksi arah | Perkiraan angka | Batas "dianggap cocok" |
|---|---|---|---|---|
| 1 | ΔLab mean total setelah harmonization (s=0.5) | turun | dari ____ → ____ | turun ≥ ___% |
| 2 | PSNR_mask Poisson+harm vs feather | ____ | ____ vs ____ dB | selisih ≤ ___ dB |
| 3 | SAD alpha pada band terbaik | minimum di band = ___ | ____ | — |
| 4 | MAE alpha (0..1) di unknown region | < ___ | ____ | — |
| 5 | SSIM_mask feather vs feather+harm | ____ | ____ vs ____ | — |
| 6 | Waktu total per citra | < ___ s | ____ | di perangkat ____ |

---

## 4. Yang **tidak** diklaim

Tulis batas klaim supaya tidak overclaim saat presentasi:

- [mis. "Saya tidak mengklaim SOTA; ini perbandingan internal pada 10 foto sendiri."]
- [mis. "Saya tidak mengklaim hasil berlaku untuk video."]
- [...]

---

## 5. Rencana analisis (tentukan sebelum melihat hasil)

Agar tidak "mencari-cari alasan setelah tahu hasil", tulis di sini:

- Metrik utama yang menentukan kesimpulan: [mis. PSNR_mask + ΔLab + suara responden]
- Metrik pendukung: [...]
- Yang dilakukan kalau hasil antar-pasangan bertentangan: [mis. "laporkan
  per pasangan, jangan hanya rata-rata; jelaskan kondisi pembeda"]
- Jumlah responden dan cara pengacakan: [mis. 5 responden, urutan panel diacak
  dengan seed 2026 lewat `scripts/survey.py`]

---

## 6. Setelah eksperimen (JANGAN diisi sebelum hasil keluar)

> Bagian ini **harus kamu tulis sendiri**. AI dilarang mengisi bagian ini.

| Hipotesis | Hasil | Didukung / Ditolak / Sebagian | Penjelasan mekanisme |
|---|---|---|---|
| H1 | | | |
| H2 | | | |
| H3 | | | |
| H4 | | | |
| H5 | | | |
| H6 | | | |

**Hipotesis yang ternyata salah, dan apa yang saya pelajari:**
[...]

**Perubahan desain yang saya lakukan setelah melihat hasil:**
[...]

**Yang akan saya uji kalau ada waktu 2x lebih banyak:**
[...]
