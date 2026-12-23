# Skenario Live Demo (≤ 8 menit) — NRP …025

Tujuan demo: membuktikan tiga hal dalam waktu sesingkat mungkin.
1. Pipeline **jalan pada input baru** yang belum pernah dilihat (bukan hasil yang sudah disiapkan).
2. Kamu **memahami tiap baris** yang kamu tunjukkan.
3. Kamu bisa **mengubah satu parameter** dan **memprediksi** dampaknya sebelum menekan Enter.

Aturan pribadi: **tidak boleh** ada langkah yang hanya "klik dan berharap".
Setiap perintah yang diketik harus bisa kamu jelaskan alasannya.

---

## 0. Persiapan 10 menit sebelum demo (di luar durasi)

```powershell
# terminal 1: siapkan folder kerja demo
New-Item -ItemType Directory -Force demo_input | Out-Null

# salin 2 file baru (foto objek + background) ke demo_input
# siapkan juga mask-nya (sudah dibuat sebelum hari-H)

# terminal 2: cek environment sekali, jangan saat demo
python -c "import cv2, pymatting, torch; print(cv2.__version__)"
```

Checklist:
- [ ] File baru sudah ada di `demo_input/` (foto objek, mask, background).
- [ ] `outputs/` sudah berisi hasil lama, jadi kalau demo gagal masih ada bahan.
- [ ] Font terminal diperbesar (dosen harus bisa membaca perintah).
- [ ] Notebook `docs/Notebook.ipynb` terbuka pada sel matting, compositing, dan harmonization.
- [ ] Slide cadangan berisi tabel hasil (kalau laptop lambat).

---

## 1. Buka dengan satu kalimat masalah (30 detik)

> "Tugas saya Track M. Saya harus memindahkan objek dari satu foto ke foto lain
> sehingga tidak terlihat seperti tempelan. Tiga penyebab utama tempelan terlihat:
> tepi yang keras, warna yang tidak cocok, dan gradien yang tidak menyambung.
> Pipeline saya menangani ketiganya dengan tiga komponen terpisah, jadi saya bisa
> menunjukkan komponen mana yang berbuat apa."

Sebutkan pemetaan digit NRP:
- D1=5 → Track M (bukan inpainting)
- D2=2 → Poisson `MIXED_CLONE`
- D3=0 → closed-form matting + trimap buatan sendiri

---

## 2. Jalankan pada input baru (90 detik)

```powershell
python run.py --fg demo_input/objek.jpg --bg demo_input/latar.jpg --mask demo_input/objek_mask.png --band 7 --feather 2 --harmonize 0.5
```

Sambil menunggu, tunjukkan **satu fungsi** baris demi baris (ini gate K4).
Rekomendasi: tunjukkan sel pembentukan trimap di notebook — pendek, jelas, dan menjawab
pertanyaan "trimap-nya dari mana?".

Poin yang harus kamu ucapkan:
- Erode/dilate mask → tiga level: 0 (pasti background), 0.5 (tidak pasti), 1 (pasti foreground).
- Closed-form matting hanya menyelesaikan alpha di piksel 0.5; piksel 0 dan 1 dianggap tetap.
- Karena itu **lebar band** mengontrol berapa banyak piksel yang "dihitung ulang".

Kalau ditanya "kenapa tidak pakai AI/SAM?":
> "Metode wajib saya closed-form. Saya tetap membaca paper 2026 (SAMA, PixelMatte)
> dan menuliskannya di docs/PIPELINE_COMPARISON.md sebagai pembanding, tapi tidak
> saya jalankan karena bobotnya tidak reproducible dalam satu perintah dan saya
> tidak bisa mempertanggungjawabkan isi jaringannya baris demi baris."

---

## 3. Tunjukkan hasil dan hubungkan ke teori (60 detik)

Buka `outputs/pairs/<nama>/grid.png` dan `zoom.png`.

Urutan menjelaskan (jangan lompat):
1. Alpha matte: di tepi, alpha bernilai antara 0 dan 1 — itu yang membuat tepi tidak bergerigi.
2. `Alpha+feather`: tepi halus, tapi **warna** objek masih dari ruangan asal → terlihat "mengambang".
3. `Poisson MIXED+harmonize`: benar-benar menempel pada gradien background, tapi
   **warna dasar objek bergeser** karena persamaan Poisson hanya menjaga gradien,
   bukan nilai rata-rata (DC) — di objek seragam, badan objek bisa "melebur".
4. `Poisson NORMAL+harm`: bukti bahwa masalah DC bukan karena mode MIXED; gradien
   sumber dipakai, tapi nilai absolut tetap diambil dari batas mask.
5. `Poisson MIXED+DC`: koreksi offset DC yang saya tambahkan — warna objek pulih,
   tetapi tekstur yang sudah diganti gradien background tidak kembali.
6. Terakhir bandingkan dengan `Alpha+harmonize` dan foto referensi: untuk tepi
   halus, alpha compositing menang karena Poisson membuang piksel alpha < 0.5.

---

## 4. Ubah satu parameter, prediksi dulu, baru jalankan (90 detik)

Pilih **satu** (dosen biasanya menyebut salah satu):

| Diminta | Perintah | Prediksi yang kamu ucapkan **sebelum** Enter |
|---|---|---|
| unknown band lebih lebar | `--band 21` | matting lebih lama (matriks lebih besar); SAD turun lalu mendatar; kalau terlalu lebar, piksel background pasti ikut dihitung → alpha bisa "bocor" |
| tepi lebih halus | `--feather 6` | tepi lebih lembut, tapi detail helai hilang dan objek tampak berkabut; SSIM_mask turun |
| harmonization penuh | `--harmonize 1.0` | ΔLab turun paling besar, tapi warna objek bergeser ke warna background (kontras tekstur hilang) |
| tanpa harmonization | `--harmonize 0` | warna objek setia pada aslinya, tapi terlihat "mengambang" di background beda cahaya |
| trimap sendiri | `--trimap demo_input/objek_trimap.png` | hasil bergantung kualitas trimap; band diabaikan |
| implementasi sendiri | `--matting cf_own` | lebih lambat, hasil mendekati pymatting (diverifikasi `pytest`), untuk menunjukkan saya paham solvernya |
| erosi mask Poisson | `--poisson-erode 0` | mask lebih lebar, sambungan gradien lebih "memaksa", risiko color bleeding naik |
| erosi mask lebih besar | `--poisson-erode 6` | color bleeding turun, tapi tepi objek terpotong lebih dalam |

Setelah dijalankan: **bandingkan dengan prediksimu**, jujur kalau meleset, dan
jelaskan sebabnya. Dosen menilai penalaran, bukan kebetulan benar.

---

## 5. Metrik: tunjukkan bahwa klaim didukung angka (60 detik)

```powershell
python -c "import pandas as pd; d=pd.read_csv('outputs/tables/metrics_summary.csv'); print(d.to_string(index=False))"
```

Ucapkan **definisi**, bukan hanya angkanya:
- SAD/MSE alpha hanya di wilayah unknown (∩ crop 200×200) — di luar itu alpha sudah pasti 0/1.
- PSNR/SSIM/LPIPS dihitung terhadap **foto acuan**: objek yang sama benar-benar dipotret di lokasi target.
- ΔLab = selisih mean/std Lab FG vs BG, harus **turun** setelah harmonization.

Kalimat yang harus ada:
> "PSNR di sini bukan ukuran persepsi. Poisson bisa kalah PSNR dari feather
> karena Poisson mengubah gradien, sementara acuannya foto asli. Karena itu saya
> tetap melaporkan LPIPS dan penilaian responden, bukan hanya PSNR."

---

## 5b. Opsional: kalau ditanya SOTA / minta pembanding deep (≤60 detik)

Jangan jadikan ini bagian wajib demo. Jalankan hanya kalau waktu masih ada dan
dosen bertanya "bagaimana dengan model deep?".

```powershell
python run.py --fg demo_input/objek.jpg --bg demo_input/latar.jpg \
              --mask demo_input/objek_mask.png --deep vitmatte
```

Yang kamu tunjukkan:
- `outputs/single/<nama>/alpha_compare.png`: alpha closed-form vs ViTMatte vs
  selisih vs GT (kalau ada).
- `SAD`/`MSE` pada **region unknown yang sama** (bukan seluruh gambar).

Kalimat yang harus ada:
> "ViTMatte hanya pembanding alpha. Composite yang dinilai tetap dari closed-form
> dan Poisson MIXED_CLONE, karena metode wajibnya itu. Saya tidak memakai model
> untuk menggantikan pipeline, dan model ini tidak masuk ablation."

Kalau model lambat/VRAM penuh: `--deep vitmatte-small`, atau lewati dan tunjukkan
`docs/PIPELINE_COMPARISON.md`.

---

## 6. Tutup dengan keterbatasan (30 detik)

Sebutkan **satu** kasus gagal yang kamu tulis sendiri di laporan, penyebab teorinya,
dan apa yang akan kamu ubah. Jangan mengaku pipeline sempurna.

Contoh arah (pakai kasusmu sendiri):
> "Di objek yang permukaannya hampir seragam, Poisson MIXED memindahkan warna
> background ke dalam objek karena solver hanya mencocokkan gradien di batas.
> Perbaikan yang saya coba adalah koreksi offset DC; hasilnya lebih baik di warna
> rata-rata tapi belum menyelesaikan color bleeding di tepi."

---

## Antisipasi Q&A

**"Kenapa trimap-nya tidak otomatis?"**
> "Trimap adalah bagian yang dinilai (D3=0 artinya trimap buatan sendiri). Saya
> membuatnya dari mask + band, dan saya sediakan jalur file trimap kalau saya mau
> membentuk unknown region mengikuti helai rambut. GrabCut juga tersedia untuk
> input cepat saat demo."

**"Kenapa harmonization 0.5, bukan 1.0?"**
> "1.0 mencocokkan mean dan std penuh. Untuk objek bertekstur di atas background
> halus, itu menekan kontras dan menggeser warna objek — objeknya melebur.
> 0.5 adalah kompromi; 1.0 saya jadikan bahan ablation, bukan disembunyikan."

**"Kenapa model deep tidak dipakai sebagai pipeline utama?"**
> "Tiga alasan: metode yang dinilai adalah closed-form + Poisson MIXED_CLONE;
> demo 50% meminta saya menjelaskan kode baris demi baris, dan isi transformer
> tidak bisa saya pertanggungjawabkan seperti solver linear; dan reproducibility
> satu perintah tanpa unduhan bobot. Jadi ViTMatte saya jadikan pembanding alpha
> di tabel terpisah (`--deep`), bukan pengganti."

**"Apa bedanya MIXED_CLONE dan NORMAL_CLONE?"**
> "NORMAL_CLONE memaksa gradien dalam mask sama dengan foreground. MIXED_CLONE
> memilih gradien yang lebih kuat antara foreground dan background, sehingga
> tekstur background yang kuat (mis. rumput) bisa masuk. Itu sebabnya saya
> mengecilkan mask (erosi 2 px) sebelum clone. Yang penting: **keduanya
> kehilangan nilai absolut (DC)** karena solver hanya membatasi gradien dan
> mengambil nilai batas dari background — itu yang saya tunjukkan dengan
> varian `poisson_dc_harm`."

**"Kenapa alpha-nya dihitung di koordinat foreground, bukan setelah ditempel?"**
> "Supaya metrik alpha tidak tercemar interpolasi saat resize/penempatan.
> Penempatan punya kesalahan sendiri; saya ingin mengukur matting secara terpisah."

**"Bagaimana kamu tahu implementasi sendiri benar?"**
> "`pytest` membandingkan `cf_own` dengan `pymatting.estimate_alpha_cf` pada crop
> yang sama; selisih rata-rata alpha harus < 0.05. Kalau saya salah menyusun
> matriks Laplacian, angka itu langsung meledak."

**"Kenapa hasil saya (dosen) terlihat lebih buruk dari gambarmu?"**
> "Kemungkinan mask-nya menyentuh tepi frame atau skalanya terlalu besar sehingga
> `seamlessClone` kehabisan margin. Saya bisa turunkan `--scale`; pipeline
> menyisakan margin 3 px secara default."

---

## Kalau ada yang gagal saat demo (rencana B)

| Gejala | Tindakan cepat | Kalimat |
|---|---|---|
| `seamlessClone` error | turunkan `--scale 0.5` | "mask-nya menyentuh tepi, Poisson butuh margin" |
| terlalu lambat | `--max-side 800` | "saya batasi resolusi; waktu turun, detail tepi sedikit hilang" |
| LPIPS tidak tersedia | tambahkan `--no-lpips` | "LPIPS butuh bobot AlexNet; kolomnya jadi n/a, metrik lain tetap" |
| hasil aneh total | buka `outputs/` hasil lama | "ini hasil run penuh sebelumnya, saya jelaskan angkanya" |

Jangan pernah mengetik perintah yang tidak kamu pahami hanya untuk menyelamatkan demo.
