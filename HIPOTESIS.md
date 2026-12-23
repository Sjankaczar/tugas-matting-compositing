# HIPOTESIS — Tugas CPMK 4 (Track M), NRP 5054241025

> **Berkas ini WAJIB di-commit SEBELUM eksperimen dijalankan.**
> Tanggal commit pertama: 2026-12-22 05:59 WIB (cek dengan `git log -- HIPOTESIS.md`)

---

## 0. Konteks singkat

Pipeline yang dievaluasi (lihat `README.md`):

| Tahap | Metode | Implementasi |
|---|---|---|
| Alpha matte | closed-form matting (Levin 2008), trimap buatan sendiri | Sel-sel `docs/Notebook.ipynb` |
| Baseline compositing | alpha blending + feathering | Sel-sel `docs/Notebook.ipynb` |
| Harmonization | pencocokan mean & std per kanal Lab | Sel-sel `docs/Notebook.ipynb` |
| Compositing kedua | Poisson `cv2.MIXED_CLONE` | Sel-sel `docs/Notebook.ipynb` |
| Metrik | SAD/MSE alpha, PSNR/SSIM/LPIPS, ΔLab, waktu | Sel-sel `docs/Notebook.ipynb` |

Data: 10 foto sendiri (21-12-2026), 4608×3456, EXIF utuh, tanpa duplikat; 10 frame
NRP di `data/frame pendamping/` semuanya menampilkan NRP `5054241025` + tanggal
`21/12/26`. Rincian per foto (nomor mengikuti tabel Hari 2 di `LOGBOOK.md`):

| # | Foto | Isi | Sesi |
|---|---|---|---|
| 1 | `IMG_20261221_112350_266.jpg` | Dinding bata putih berlumut + tanah | Pagi outdoor (11:23) |
| 2 | `IMG_20261221_112920_256.jpg` | Tembok putih polos | Pagi outdoor (11:29) |
| 3 | `IMG_20261221_113539_106.jpg` | Case putih bulat di trotoar | Pagi outdoor (11:35) |
| 4 | `IMG_20261221_114011_610.jpg` | Jalan perumahan + mobil | Pagi outdoor (11:40) |
| 5 | `IMG_20261221_191610_481.jpg` | Anggrek dalam pot, latar dinding krem | Malam indoor (19:16) |
| 6 | `IMG_20261221_192453_615.jpg` | Kemoceng dipegang tangan, latar krem | Malam indoor (19:24) |
| 7 | `IMG_20261221_195950_458.jpg` | Kotak produk herbal di meja kayu | Malam indoor (19:59) |
| 8 | `IMG_20261221_200001_894.jpg` | Meja kayu kosong (latar alami #7) | Malam indoor (20:00) |
| 9 | `IMG_20261221_200224_414.jpg` | Meja besi bulat kosong (latar alami #10) | Malam indoor (20:02) |
| 10 | `IMG_20261221_200310_211.jpg` | Kotak produk herbal di meja besi (lokasi target) | Malam indoor (20:03) |

Kandidat kondisi sulit yang tersedia:

- Objek bertepi halus: #5 anggrek (pot menyentuh tepi bawah frame) dan #6 kemoceng
  (ujung kiri terpotong tepi frame).
- Latar bertekstur: #1 dinding bata; latar halus: #2 tembok polos, #8/#9 meja.
- Pasangan latar alami satu sesi: #7 di atas #8, #10 di atas #9.
- Kandidat foto acuan: #10 (kotak di meja besi, lokasi target) atau #7 (kotak di
  meja kayu).

Catatan: `data/pairs.csv` belum ada saat hipotesis ini ditulis. Rujukan "#n" di
bawah mengikuti nomor foto di atas.

---

## 1. Hipotesis utama

**H1.** Harmonization Lab (mean/std per kanal, `strength=0.5`) adalah komponen yang
memberi perbaikan terbesar pada pasangan lintas sesi (objek malam indoor #5/#6/#7/#10
di atas latar pagi outdoor #1/#2/#4, atau case pagi #3 di atas meja malam #8/#9):
ΔLab mean total turun dan penilaian responden membaik dibanding `feather`; pada
pasangan satu sesi yang sudah sewarna (#7↔#8, #10↔#9) perbaikannya kecil atau netral,
bahkan bisa menurunkan PSNR/SSIM_mask.

**Alasan teoritis:** Foto indoor malam (lampu ruangan,
dinding krem/abu-abu) dan luar pagi (cahaya alami, bata/jalan) punya statistik Lab
berbeda, terutama kanal L dan b (kuning-biru). `match_lab_stats` menggeser mean/std
foreground ke statistik latar, sehingga ketidakcocokan warna global mengecil. Pada
pasangan satu sesi, foreground dan latar sudah berasal dari iluminasi yang sama, jadi
koreksi global hanya menggeser sedikit (pada `s=0.5` kira-kira separuh selisih mean
sebelum clipping) dan bisa menggeser warna asli objek.

**Cara menguji:** bandingkan `feather` vs `feather_harm` (dan `poisson` vs
`poisson_harm`) pada `outputs/tables/lab_stats.csv` untuk semua pasangan,
`metrics_per_pair.csv`/`metrics_summary.csv` untuk pasangan ber-referensi, serta
suara responden; pisahkan pasangan lintas sesi dan satu sesi.

**Apa yang akan membuktikan H1 salah:** kalau setelah harmonization `strength=0.5`
ΔLab mean total tidak turun konsisten pada pasangan lintas sesi, atau penilaian
responden terhadap `feather_harm` tidak lebih baik daripada `feather`, atau
keuntungannya justru lebih besar di pasangan satu sesi.

---

## 2. Hipotesis sekunder (pilih minimal 3, isi sendiri)

### H2 — Pengaruh lebar unknown band trimap

**Klaim:** Pada objek bertepi halus (#5 anggrek, #6 kemoceng), SAD/MSE alpha tertinggi
di band 3 px, turun nyata saat band diperlebar ke 7–15 px, lalu mendatar (atau
sedikit membaik/memburuk) di 31 px. Pada objek kotak keras (#7, #10), band 7 sudah
mendekati minimum dan band 15/31 tidak banyak menolong.

**Mekanisme:** Band 3 px membuat helai kemoceng/kelopak yang berjarak >3 px dari tepi mask
tetap dilabeli foreground/background pasti, sehingga closed-form tidak punya
kesempatan memulihkan alpha semi-transparannya. Band 15–31 px memasukkannya ke
unknown, tetapi jumlah piksel unknown membesar sehingga sistem linear lebih besar
dan waktu matting naik; terlalu lebar juga mengurangi piksel pasti (constraint) di
sekitar objek. Kotak keras hanya punya transisi sempit sehingga band kecil cukup.

**Uji:** `outputs/tables/ablation_band_<pasangan_pertama>.csv`, nilai
`[3, 7, 15, 31]` (ablation dijalankan pada pasangan pertama manifest; lihat catatan
di bagian 3).

**Falsifikasi:** kalau SAD/MSE objek bertepi halus sudah minimum di band 3 atau
tidak berubah berarti dari 3 ke 15/31; atau kalau band 31 selalu paling akurat tanpa
kenaikan waktu yang terukur.

### H3 — Pengaruh sigma feathering

**Klaim:** Ada nilai optimum di sekitar sigma 1–2 px: SSIM_mask/PSNR terhadap
referensi lebih baik daripada sigma 0 (tepi terlalu keras/bergerigi), tetapi sigma
4–8 px menurunkan SSIM_mask karena tepi melebar dan detail halus (kelopak, helai kemoceng,
tulisan kotak) ikut kabur; `edge_sharpness` turun monoton seiring sigma.

**Mekanisme:** Gaussian blur pada alpha melebarkan transisi 0→1 dan mengurangi
komponen frekuensi tinggi; sigma kecil menutupi ketidaksempurnaan mask/trimap, sigma
besar membuat halo semi-transparan berlebih di atas background dan mengencerkan
detail foreground.

**Uji:** `outputs/tables/ablation_feather_<pasangan_pertama>.csv`, nilai
`[0, 1, 2, 4, 8]`.

**Falsifikasi:** kalau PSNR/SSIM monoton naik sampai sigma 8, atau sigma 0 selalu
terbaik tanpa penalti pada tepi, atau tidak ada penurunan kualitas di 4–8 px.

### H4 — Kekuatan harmonization dan "peleburan" objek

**Klaim:** ΔLab mean total turun monoton saat strength naik dari 0 ke 1.0, tetapi
kualitas citra terhadap referensi/persepsi tidak monoton: pada pasangan beda
iluminasi yang ber-referensi, PSNR/SSIM/penilaian responden memuncak di sekitar
0.5–0.75 dan tidak lebih baik di 1.0; pada pasangan satu sesi, strength ≥ 0.75
mulai menggeser warna asli kotak dan menurunkan skor.

**Mekanisme:** Rumus `(1-s)·F + s·target` dengan target mean/std background; pada
s=1.0 statistik foreground diganti penuh, sehingga albedo/warna khas objek ditarik ke
rata-rata latar. Clamp rasio std (0.6–1.6) mencegah ledakan kontras tetapi tidak
mengembalikan warna asli; untuk objek berwarna di latar dominan (kotak di meja,
anggrek di dinding krem) pergeseran ini terasa dan menurunkan kemiripan dengan acuan.

**Uji:** `outputs/tables/ablation_harmonize_<pasangan_pertama>.csv`, nilai
`[0, 0.25, 0.5, 0.75, 1.0]`; `lab_stats.csv`; perbandingan `feather_harm` vs
`feather`.

**Falsifikasi:** kalau PSNR/SSIM/penilaian responden terus naik sampai strength 1.0
di semua pasangan, atau ΔLab tidak turun monoton, atau strength 1.0 tidak
menimbulkan pergeseran warna yang tampak pada objek berwarna.

### H5 — Poisson vs alpha blending

**Klaim:** Poisson `MIXED_CLONE` + harmonization (`poisson_harm`) lebih disukai
responden pada sambungan tepi kotak keras (#7/#10 di meja) dibanding
`feather_harm`, tetapi PSNR/SSIM_mask-nya lebih rendah karena komponen DC hilang dan
warna dasar kotak bergeser; `poisson_dc_harm` menaikkan PSNR dibanding
`poisson_harm` tetapi belum tentu melampaui `feather_harm`. Pada objek bertepi halus
(#5 anggrek, #6 kemoceng), semua varian Poisson lebih buruk daripada alpha blending
karena piksel α<0.5 di luar mask biner dibuang.

**Mekanisme:** Persamaan Poisson hanya membatasi gradien; nilai absolut ditentukan
dari batas mask (warna background di sekitar objek), sehingga interior objek
bergradien halus berubah warna. Mask `alpha>0.5` yang di-erode 2 px membuang piksel
transisi; kelopak/helai kemoceng tipis dengan α<0.5 tidak tersalin (kembali ke background).
`poisson_normal_harm` memakai gradien sumber tetapi tetap kehilangan DC. Koreksi DC
menambah offset nol di batas dan penuh di interior, memulihkan warna dasar tetapi
tidak mengembalikan gradien latar yang sudah masuk ke tekstur.

**Uji:** `metrics_summary.csv`/`metrics_per_pair.csv` kolom PSNR/SSIM/LPIPS untuk
keenam varian; tally `scripts/survey.py` (3 metode default: `feather`,
`feather_harm`, `poisson_harm`).

**Falsifikasi:** kalau `poisson_harm` mengungguli `feather_harm` di PSNR/SSIM_mask
pada pasangan kotak keras dan tetap menang di survei; atau `poisson_dc_harm` tidak
memperbaiki PSNR dibanding `poisson_harm`; atau Poisson tidak kehilangan tepi halus
pada anggrek/kemoceng.

### H6 — Kondisi sulit (opsional)

**Klaim:** Penurunan kualitas paling jelas terjadi pada objek bertepi halus (#5
anggrek, #6 kemoceng) yang ditempel ke latar bertekstur dan berbeda iluminasi (#1 dinding
bata atau #4 jalan), bukan pada kotak keras di meja halus (#7/#10): artefak tepi
(halo, helai hilang) dan pergeseran warna terbesar ada di pasangan tersebut.

**Mekanisme:** Kelopak dan helai kemoceng punya banyak piksel campuran, kontras lokal rendah
terhadap dinding krem, dan sebagian objek menyentuh/terpotong tepi frame sehingga
trimap sulit; latar bata/jalan punya gradien kuat yang bersaing dengan gradien
foreground di `MIXED_CLONE`. Kotak keras di meja halus punya tepi tegas dan latar
rendah tekstur sehingga lebih mudah dicocokkan.

**Uji:** `metrics_per_pair.csv` dan `lab_stats.csv` per pasangan; inspeksi
`grid.png`/`zoom.png`; bandingkan kategori tepi halus vs kotak keras dan latar
bertekstur vs halus. (Untuk pasangan tanpa referensi, PSNR/SSIM/LPIPS `n/a`; nilai
utama adalah alpha metrics, ΔLab, visual, dan suara responden.)

**Falsifikasi:** kalau penurunan/tanda artifak terbesar justru muncul pada kotak
keras di meja halus, atau latar bertekstur tidak memperburuk hasil dibanding latar
polos pada objek bertepi halus.

---

## 3. Prediksi kuantitatif

| # | Metrik | Prediksi arah | Perkiraan angka | Batas "dianggap cocok" |
|---|---|---|---|---|
| 1 | ΔLab mean total setelah harmonization (s=0.5) | turun | dari ±45 → ±22 (lintas sesi); ±9 → ±5 (satu sesi) | turun ≥ 25% |
| 2 | PSNR_mask Poisson+harm vs feather | lebih rendah (pada pasangan acuan satu sesi) | ±26 vs ±29 dB | selisih ≤ 4 dB |
| 3 | SAD alpha pada band terbaik | minimum di band = 15 | ≈ 1,8×10⁵ (skala 0–255, crop 200×200, soft-edge) | — |
| 4 | MAE alpha (0..1) di unknown region | < 0,10 | ≈ 0,06 di band terbaik | — |
| 5 | SSIM_mask feather vs feather+harm | naik tipis pada pasangan beda iluminasi; netral di pasangan satu sesi | 0,76 → 0,80 (beda iluminasi); 0,90 → 0,90 (satu sesi) | naik ≥ 0,02 pada pasangan beda iluminasi |
| 6 | Waktu total per citra | < 60 s | ≈ 25 s (setelah pemanasan JIT) | di laptop Windows 11, AMD64, RTX 4060 Laptop, Python 3.12.6, OpenCV 4.13.0 |

Catatan prediksi:

- Persentase ΔLab dihitung dari `dmean_total` sebelum vs sesudah harmonization pada
  `lab_stats.csv`; bacaan aktual bisa bergeser karena clipping dan perbedaan
  `fg_mask` (α ≥ 0.9).
- PSNR/SSIM/LPIPS hanya terhitung pada pasangan yang punya `reference`; selisih
  antar-metode diperkirakan lebih kecil pada `PSNR_mask`/`SSIM_mask` karena crop-nya
  mencakup latar di sekitar objek.
- Ablation di `run_all.py` memakai pasangan pertama manifest (`first_pair`). Kalau
  yang pertama adalah kotak keras, SAD absolut diperkirakan lebih kecil dan band
  optimum bergeser ke 7; kalau yang pertama objek bertepi halus, angka di tabel
  berlaku. Urutan manifest ditentukan sebelum eksperimen dan tidak diubah setelah
  melihat hasil.
- Waktu diukur `time.perf_counter()` setelah pemanasan JIT numba/pymatting; run
  pertama bisa lebih lama beberapa puluh detik.

---

## 4. Yang **tidak** diklaim

- Tidak mengklaim SOTA atau generalisasi di luar 10 foto ini; ini perbandingan
  internal pada dataset sendiri (10 foto, 1 kamera ponsel, 2 sesi).
- Tidak mengklaim hasil berlaku untuk video atau semua jenis tepi halus; hanya
  anggrek #5 dan kemoceng #6 yang mewakili kategori tepi halus.
- Tidak mengklaim pipeline menghasilkan bayangan/pantulan realistis; tidak ada
  shadow generation di pipeline ini.
- Tidak mengklaim `--deep` (ViTMatte) sebagai metode wajib/pembanding setara; deep
  hanya `ext_` opsional dan tidak masuk hipotesis/ablation.
- Tidak mengklaim PSNR/SSIM/LPIPS pada pasangan tanpa foto acuan; metrik itu `n/a`.
- Tidak mengklaim harmonization global mampu mengoreksi pencahayaan lokal yang
  tidak merata (mis. satu sisi objek kena lampu); ia hanya mencocokkan statistik
  global.

---

## 5. Rencana analisis

- Metrik utama yang menentukan kesimpulan: ΔLab mean total (`lab_stats.csv`),
  PSNR_mask/SSIM_mask untuk pasangan ber-referensi, SAD/MSE/MAE alpha pada crop
  200×200, dan suara responden (`scripts/survey.py tally`).
- Metrik pendukung: LPIPS, waktu per tahap, inspeksi `grid.png`/`zoom.png`.
- Yang dilakukan kalau hasil antar-pasangan bertentangan: laporkan per pasangan
  (`metrics_per_pair.csv`), jangan hanya rata-rata; kelompokkan berdasarkan kategori
  (tepi halus vs kotak keras, latar bertekstur vs halus, lintas sesi vs satu sesi,
  ber-referensi vs tanpa referensi) lalu jelaskan kondisi pembedanya.
- Jumlah responden dan cara pengacakan: minimal 5 responden, urutan 3 panel
  (`feather`, `feather_harm`, `poisson_harm`) diacak dengan seed 2026 lewat
  `scripts/survey.py make --n 5`; suara per metode/panel dilaporkan apa adanya.
- Aturan berhenti: seluruh pasangan di `data/pairs.csv` dijalankan sekali dengan
  `python run_all.py`; kalau ada bug, perbaiki kode lalu jalankan ulang semua (bukan
  hanya pasangan yang menguntungkan). Perubahan hipotesis/prediksi setelah melihat
  hasil dicatat tanggal + alasannya di `LOGBOOK.md` dan tidak menimpa versi awal
  yang sudah di-commit.

---

## 6. Setelah eksperimen (JANGAN diisi sebelum hasil keluar)

| Hipotesis | Hasil | Didukung / Ditolak / Sebagian | Penjelasan mekanisme |
|---|---|---|---|
| **H1 — harmonisasi Lab membantu pasangan lintas sesi dan memperbaiki persepsi.** | Pada strength 0→0.5, jarak mean Lab turun 28.452→14.202 untuk `anggrek_bata` dan 125.648→62.815 untuk `kemoceng_tembok`. Namun survei memilih `feather` dibanding `feather_harm` pada dua pasangan ini: 3–1 dan 4–0. | **Campuran.** | Statistik mean warna mendukung efek harmonisasi, tetapi pilihan responden tidak mendukung klaim bahwa hasilnya lebih realistis pada dua pasangan lintas sesi yang disurvei. Tidak ada reference komposit yang sesuai untuk menguji kualitas objektif pasangan lintas sesi. |
| **H2 — band unknown yang lebih lebar menurunkan error alpha pada tepi halus, dengan biaya waktu.** | Untuk anggrek, MAE turun 0.1625 (band 3) ke minimum 0.1060 (band 15), lalu 0.1097 (band 31). Untuk kemoceng, MAE turun 0.2596→0.1557 dari band 3 ke 31. SAD_255 justru naik 245,708→925,006 dan 230,677→843,284 karena piksel unknown bertambah. Waktu naik 0.12→14.57 detik (anggrek) dan 0.05→4.81 detik (kemoceng). | **Sebagian didukung.** | MAE mendukung perbaikan saat band melebar, terutama untuk kemoceng; prediksi SAD turun tidak didukung. SAD harus dibaca bersama jumlah piksel unknown. |
| **H3 — sigma feather sekitar 1–2 px memberi kompromi terbaik; sigma besar mengaburkan tepi.** | Edge sharpness turun dari sigma 0 ke 8 pada semua pasangan; misalnya anggrek 0.2104→0.0858 dan kemoceng 0.0855→0.0514. Pada dua pasangan dengan reference, sigma 0 memberi PSNR/SSIM tertinggi: kayu 21.456/0.9344; besi 27.693/0.9065. | **Sebagian didukung.** | Penurunan ketajaman tepi saat sigma naik terlihat, tetapi optimum sigma 1–2 tidak didukung metrik reference; sigma 0 sedikit lebih baik untuk dua acuan yang tersedia. |
| **H4 — kekuatan harmonisasi menurunkan jarak mean Lab, tetapi kekuatan tinggi dapat menurunkan kemiripan.** | Jarak mean Lab turun hampir monoton sampai strength 1. Pada `kotak_kayu`, PSNR/SSIM strength 0 adalah 21.442/0.9331 dan strength 0.5 adalah 21.336/0.9298. Pada `kotak_besi`, 27.686/0.9064 turun menjadi 27.621/0.9058. | **Sebagian didukung.** | Penurunan jarak warna terjadi, sementara reference satu sesi menunjukkan skor terbaik di strength 0, bukan 0.5–0.75. Klaim tentang pasangan lintas sesi belum bisa diuji secara objektif. |
| **H5 — Poisson harmonized disukai untuk kotak keras, tetapi menurunkan skor; koreksi DC membantu sebagian.** | Pada kayu, feather-harmonized 21.336/0.9298; mixed 19.159/0.8868; normal 19.600/0.8964; DC 19.250/0.8884. Pada besi, feather-harmonized 27.621/0.9058; mixed 26.924/0.8958; normal 26.932/0.8959; DC 27.005/0.8960. Dari survei dua kotak, pilihan `poisson_harm` hanya 1/10; `feather` mendapat 4/10 dan `feather_harm` 5/10. | **Tidak didukung pada dua acuan dan survei ini.** | Semua varian Poisson mendapat PSNR/SSIM lebih rendah daripada feather-harmonized; DC memperbaiki mixed sedikit tetapi tidak menyamai baseline. |
| **H6 — kondisi tepi halus/latar sulit lebih rentan terhadap artefak daripada kotak di latar halus.** | Fraksi unknown pada trimap: anggrek 17.74%, kemoceng 8.69%, kayu 2.03%, besi 0.96%, `earbuds_paving_notebook` 1.23%. Grid visual menunjukkan artefak Poisson pada sejumlah kasus, tetapi tidak ada metrik reference yang sebanding untuk pasangan lintas sesi/tepi halus. | **Belum dapat dinilai secara menyeluruh.** | Fraksi unknown menandakan area yang diminta untuk diestimasi, bukan ukuran error. Jumlah kasus dan acuan tidak cukup untuk menyimpulkan efek kategori secara kuat. |

**Hipotesis yang ternyata salah, dan apa yang saya pelajari:**

Berdasarkan penilaian pemilik tugas di `docs/Notebook.ipynb` bagian 7:

- **H5 — Tidak didukung pada dua acuan dan survei ini.** Semua varian Poisson mendapat PSNR/SSIM lebih rendah daripada feather-harmonized; DC memperbaiki mixed sedikit tetapi tidak menyamai baseline.
- **H1 — Campuran.** Statistik mean warna mendukung efek harmonisasi, tetapi pilihan responden tidak mendukung klaim bahwa hasilnya lebih realistis pada dua pasangan lintas sesi yang disurvei. Tidak ada reference komposit yang sesuai untuk menguji kualitas objektif pasangan lintas sesi.
- **H2 — Sebagian didukung.** MAE mendukung perbaikan saat band melebar, terutama untuk kemoceng; prediksi SAD turun tidak didukung. SAD harus dibaca bersama jumlah piksel unknown.
- **H3 — Sebagian didukung.** Penurunan ketajaman tepi saat sigma naik terlihat, tetapi optimum sigma 1–2 tidak didukung metrik reference; sigma 0 sedikit lebih baik untuk dua acuan yang tersedia.
- **H4 — Sebagian didukung.** Penurunan jarak warna terjadi, sementara reference satu sesi menunjukkan skor terbaik di strength 0, bukan 0.5–0.75. Klaim tentang pasangan lintas sesi belum bisa diuji secara objektif.
- **H6 — Belum dapat dinilai secara menyeluruh.** Fraksi unknown menandakan area yang diminta untuk diestimasi, bukan ukuran error. Jumlah kasus dan acuan tidak cukup untuk menyimpulkan efek kategori secara kuat.

Keterbatasan eksperimen (disalin dari `docs/Notebook.ipynb` bagian 7):

- Hanya lima pasangan; perbandingan kategori kondisi bersifat deskriptif.
- GT alpha hanya tersedia untuk anggrek dan kemoceng, dan metrik dihitung pada crop serta piksel unknown saja. Tiga pasangan lain tidak dapat dinilai dengan SAD/MSE alpha.
- Reference komposit hanya tersedia untuk kotak kayu dan besi. Karena itu PSNR/SSIM tidak menilai pasangan lintas sesi, anggrek/kemoceng, atau case putih.
- Reference yang dipakai adalah foto foreground asli, bukan ground-truth komposit hasil pemotretan dengan background baru. Perbedaan posisi, pencahayaan, dan background ikut memengaruhi PSNR/SSIM; metrik tersebut bukan penilaian murni kualitas blending.
- Survei hanya melibatkan lima responden dan empat pasangan; tidak cukup untuk generalisasi luas.
- Waktu komputasi bergantung pada mesin; angka di notebook berasal dari satu eksekusi bersih (Restart & Run All).

**Perubahan desain yang saya lakukan setelah melihat hasil:**

Disalin dari bagian "Perubahan yang dicoba dan hasilnya" di `docs/Notebook.ipynb` bagian 7:

- **Lebar band trimap 3, 7, 15, 31 px:** area unknown dan waktu komputasi bertambah saat band melebar. MAE alpha membaik pada dua pasangan tepi halus, tetapi SAD total bertambah karena jumlah piksel yang dihitung juga meningkat.
- **Sigma feather 0, 1, 2, 4, 8:** ketajaman tepi turun konsisten. Untuk dua pasangan yang punya reference, hasil terbaik menurut PSNR/SSIM berada di sigma 0; feather yang lebih besar tidak memperbaiki skor.
- **Strength harmonisasi 0, 0.25, 0.5, 0.75, 1:** jarak mean Lab menuju background turun saat strength meningkat. Namun pada kayu dan besi, skor reference memburuk dari strength 0; survei juga lebih sering memilih feather tanpa harmonisasi untuk anggrek dan kemoceng.
- **Poisson mixed, normal, dan koreksi DC:** DC menaikkan skor sedikit dibanding mixed pada kayu (19.159→19.250 dB) dan besi (26.924→27.005 dB), tetapi keduanya tetap di bawah feather-harmonized. Kasus visual case putih dan anggrek juga menunjukkan Poisson dapat merusak objek/tepi.

**Eksperimen lanjutan yang belum dilakukan:**

Eksperimen tambahan di luar pengujian dan ablation yang dilaporkan tidak dilakukan pada tugas ini.
