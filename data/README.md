# Panduan folder `data/`

Semua yang dibaca `run_all.py` ada di sini. Struktur:

```
data/
├── raw/              # WAJIB: 10 foto asli + foto acuan (EXIF utuh)
├── frame pendamping/ # foto frame NRP + tanggal (EXIF utuh; ikut diaudit)
├── masks/            # mask biner foreground (putih = objek)
├── trimaps/        # trimap buatan sendiri, 3 level: 0 / 128 / 255
├── gt_alpha/       # anotasi alpha manual di dalam crop 200x200 (PNG grayscale)
├── backgrounds/    # foto background target
├── survey/         # lembar penilaian responden + hasil tally
├── pairs.example.csv
└── pairs.csv       # manifest eksperimen (kamu buat dari contoh)
```

> **Tidak ada data cadangan.** `run_all.py` hanya membaca `data/pairs.csv`.
> Kalau manifest itu belum ada, perintah berhenti dengan pesan error — tidak
> ada data sintetis yang dipakai diam-diam.

---

## 1. `raw/` — foto wajib

| Aturan | Detail |
|---|---|
| Jumlah | minimal **10 foto** objek, dipotret sendiri |
| Frame NRP | **setiap** foto punya 1 foto pendamping berisi kertas **NRP + tanggal**, diambil di lokasi yang sama; simpan di `data/raw/` atau `data/frame pendamping/` (audit memindai keduanya) |
| Format | JPEG langsung dari kamera/HP (`*.jpg`), jangan dikompres ulang |
| EXIF | wajib utuh: jangan lewat WhatsApp/Telegram/Instagram, jangan screenshot, jangan "save for web" |
| Nama | bebas tapi konsisten, mis. `fg_rambut_001.jpg`, `ref_rambut_001.jpg`, `frame_nrp_001.jpg` |

Komposisi yang **wajib** ada:

- ≥ 2 objek **bertepi halus**: rambut, bulu, kain tipis, daun, asap.
- ≥ 2 pasangan FG–BG dengan **perbedaan pencahayaan nyata**: dalam vs luar
  ruangan, siang vs malam, lampu hangat vs cahaya dingin.
- ≥ 1 **foto acuan**: objek yang sama benar-benar dipotret di lokasi target.
  Ini ground truth untuk PSNR/SSIM/LPIPS, jadi sudut, skala, dan posisinya
  sedekat mungkin dengan rencana penempatan.

Cek EXIF otomatis:

```powershell
python run_all.py --quick --no-ablation
# -> outputs/tables/data_audit.csv  (ada/tidak EXIF, tanggal, kamera)
```

Audit memindai `data/raw/` dan `data/frame pendamping/`; kolom `folder` dan
`is_frame` di CSV membedakan foto objek dan frame NRP.

Kalau kolom tanggal kosong, file kemungkinan sudah kehilangan EXIF → foto ulang.

### Penamaan data eksternal

Data dari internet, dataset publik, atau hasil AI **hanya boleh sebagai pembanding**
dan **wajib** diawali `ext_`:

```
data/raw/ext_contoh_dataset.jpg
data/backgrounds/ext_latar_buatan_ai.png
```

Data berawalan `ext_` tidak dihitung sebagai 10 foto wajib.

---

## 2. `masks/` — mask biner

- PNG grayscale, putih (255) = objek, hitam (0) = background.
- Boleh dari seleksi manual (GIMP/Photoshop/Photopea) atau `src.trimap.grabcut_mask`
  untuk kasus cepat.
- Tepi mask **tidak perlu** halus — justru bagus kalau agak kasar, karena
  closed-form matting yang akan memperhalus di dalam unknown band.
- Usahakan objek **tidak menyentuh tepi frame**; `cv2.seamlessClone` butuh margin.

---

## 3. `trimaps/` — trimap buatan sendiri

Tiga nilai saja:

| Nilai | Arti |
|---|---|
| 0 (hitam) | background pasti |
| 128 (abu-abu) | **tidak pasti** — di sinilah closed-form matting menyelesaikan alpha |
| 255 (putih) | foreground pasti |

Dua cara, pilih salah satu per baris manifest:

1. **Dari mask + band** (cepat): isi kolom `mask` saja, atur `band`.
   `band` = lebar unknown band di sekitar tepi (piksel).
2. **File trimap sendiri** (paling manual, nilainya untuk tugas): isi kolom `trimap`.
   Kelebihannya kamu bisa membentuk unknown region mengikuti helai rambut atau
   bagian tembus pandang, tidak sekadar cincin seragam.

Kalau kolom `trimap` diisi, `band` diabaikan.

---

## 4. `gt_alpha/` — anotasi alpha manual (untuk SAD/MSE)

- Dibuat **manual**, bukan hasil program (kalau hasil program, metriknya jadi mengukur diri sendiri).
- Satu pasangan minimal **2 crop 200×200** di tepi paling sulit (rambut, kain tipis).
- Format: PNG grayscale, nilai 0..255.
- Ukuran file **sama dengan foto FG asli**, tapi nilainya hanya diisi di dalam crop;
  di luar crop boleh 0. Region di luar crop tidak dipakai menghitung metrik.
- Isi juga `gt_crop_x0, gt_crop_y0, gt_crop_x1, gt_crop_y1` di `pairs.csv` agar
  metrik hanya dihitung di area yang benar-benar dianotasi.

Cara cepat membuat anotasi alpha di GIMP:

1. Buka foto FG, buat seleksi di tepi objek, `Select > Grow` beberapa piksel.
2. Mask selection, lalu lukis abu-abu hanya pada piksel yang benar-benar
   semi-transparan (helai rambut di atas background).
3. Isi 0 dan 255 untuk area yang pasti.
4. Crop 200×200 di sekitar tepi, ekspor sebagai PNG grayscale.
5. Simpan sebagai `data/gt_alpha/<nama>_crop.png` (kanvas tetap seukuran foto FG;
   crop ditempel di posisi aslinya).

Kalau langkah 4–5 terasa rumit, simpan crop kecil terpisah dan catat koordinatnya
di `pairs.csv`; pipeline memakai koordinat itu untuk membatasi perhitungan.

---

## 5. `backgrounds/` — background target

- Foto lokasi tujuan, diambil sendiri, EXIF utuh.
- Usahakan ada area yang "masuk akal" untuk ditempeli objek (permukaan datar,
  lantai, meja).
- Untuk kasus sulit: background bertekstur kuat (rumput, keramik) atau
  pencahayaan lokal (lampu, jendela).

---

## 6. `pairs.csv` — manifest eksperimen

Copy dari `pairs.example.csv`:

```powershell
Copy-Item data/pairs.example.csv data/pairs.csv
```

Isi kolom:

| Kolom | Wajib | Isi |
|---|---|---|
| `name` | ya | nama pendek, jadi nama folder di `outputs/pairs/` |
| `fg` | ya | path foto objek |
| `bg` | ya | path background target |
| `mask` | salah satu | path mask biner |
| `trimap` | salah satu | path trimap; kalau diisi, `band` diabaikan |
| `gt_alpha` | untuk SAD/MSE | path anotasi alpha |
| `reference` | untuk PSNR/SSIM/LPIPS | foto acuan objek di lokasi target |
| `gt_crop_x0..y1` | disarankan | kotak crop 200×200 |
| `band` | tidak | lebar unknown band (default 7) |
| `feather` | tidak | sigma feathering (default 2.0) |
| `harmonize` | tidak | kekuatan harmonization 0..1 (default 0.5) |
| `scale` | tidak | skala penempatan; kosong = otomatis (~50% tinggi kanvas) |
| `offset_x`, `offset_y` | tidak | posisi kiri-atas; kosong = tengah |
| `matting` | tidak | `cf` (pymatting) atau `cf_own` (implementasi sendiri) |

Path relatif dihitung dari **root repo**, bukan dari folder `data/`.

Kalau `pairs.csv` belum ada, `run_all.py` berhenti dengan pesan error. Tidak ada
data cadangan — semua angka yang keluar berasal dari manifestmu sendiri.

---

## 7. `survey/` — penilaian responden

Dibuat otomatis:

```powershell
python scripts/survey.py make --n 5    # lembar A/B/C dengan urutan diacak
# isi kolom choice (A/B/C) di data/survey/votes.csv
python scripts/survey.py tally         # -> tally.csv + tally.md
```

`labels.json` berisi kunci jawaban (panel A = metode apa). **Jangan** ditunjukkan
ke responden. Simpan `votes.csv` apa adanya sebagai bukti.

---

## 8. Etika

- Minta izin orang yang muncul di foto; tulis pernyataan izin di bagian bawah `README.md`.
- Jangan memotret orang tanpa izin, apalagi di area privat.
- Jangan memakai foto dari internet sebagai data wajib.
- Kalau memakai aset berlisensi (foto stok, dataset), catat sumber + lisensi di
  `AI_DECLARATION.md` atau laporan, dan beri awalan `ext_` pada nama file.
