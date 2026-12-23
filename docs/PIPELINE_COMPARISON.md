# Perbandingan Pipeline Matting & Compositing (2024–2026) dan Pilihan untuk NRP …025

Dokumen ini menjawab satu pertanyaan: **pipeline mana yang paling masuk akal dipakai
untuk tugas CPMK 4 dengan kombinasi D1=5 (Track M), D2=2 (`MIXED_CLONE`), D3=0
(closed-form matting + trimap sendiri)?**

Sumber: pencarian arXiv API (Desember 2026) untuk kata kunci *image matting*,
*image harmonization*, *image compositing*. Nomor arXiv dicantumkan agar bisa
diverifikasi. Angka yang dikutip adalah **klaim penulis paper** (dari abstrak),
bukan hasil pengukuran ulang.

---

## 1. Empat sub-tugas yang harus dirangkai

Compositing yang meyakinkan = **placement → blending → harmonization → shadow**.
Pipeline modern menggabungkan semuanya; pipeline tugas ini hanya mengerjakan
**blending + harmonization** (sesuai spesifikasi), dengan placement sederhana.

Karena itu pertanyaannya bukan "model mana yang SOTA", tapi **"rangkai komponen
mana yang paling bisa dipertanggungjawabkan"**.

---

## 2. Peta pipeline yang ada (2024–2026)

| # | Pipeline | Inti | Perlu trimap? | Biaya | Deterministik | Kualitas | Bisa dijelaskan saat demo? |
|---|---|---|---|---|---|---|---|
| P1 | **Klasik Lengkap**: mask → trimap → **closed-form matting** → alpha blending/feather → **Poisson MIXED** → **Lab mean/std** | solver linear sparse (Levin 2008) + PDE Poisson (Pérez 2003) | ya (dibuat sendiri) | detik, CPU | ya | bagus di tepi halus; gagal di objek seragam (Poisson) | **sangat bisa** — tiap baris ada teorinya |
| P2 | **Klasik + foregorund estimation**: P1 + `estimate_foreground_ml` (Germer 2020) | decontamination tepi sebelum blend | ya | +0.1 s | ya | halo jauh berkurang | bisa |
| P3 | **Trimap-free realtime**: MODNet / RVM (2020–2021) | segmentasi+alpha satu jaringan, portrait-oriented | tidak | ~30 fps GPU | tidak (bobot) | bagus untuk orang, lemah untuk objek umum | sedang (perlu jelaskan arsitektur) |
| P4 | **Trimap-guided transformer**: ViTMatte (2023), **MEMatte** (arXiv 2412.10702) | attention + trimap; MEMatte menurunkan memori ~88% di high-res | ya | GPU | tidak | SOTA di Composition-1K | sulit (butuh jelaskan backbone) |
| P5 | **Foundation-model interaktif**: **SAMA** (arXiv 2601.12147, AAAI 2026), **SAM2Matting** (arXiv 2606.27339, ECCV 2026) | SAM/SAM2 + head matting → prompt point/box langsung jadi alpha | tidak (prompt) | GPU, ratusan MB | tidak | sangat baik, generalisasi kuat | sedang |
| P6 | **Diffusion pixel-space matting**: **RenderMatte** (arXiv 2608.08487), **PixelMatte** (arXiv 2611.34929), **X-Matte** (arXiv 2611.33874) | adaptasi diffusion/flow model ke prediksi alpha di pixel space | RenderMatte: ya; PixelMatte: ya; X-Matte: tidak | GPU besar, multi-step (X-Matte 1 langkah) | tidak | SOTA 2026; PixelMatte klaim SAD/gradient turun 24–44% vs RenderMatte di P3M-500-NP & AM-2K | sulit (butuh GPU + bobot, sulit dipertanggungjawabkan baris-per-baris) |
| P7 | **Deep harmonization**: R2R (arXiv 2508.09746, 2025), iPAD (arXiv 2612.03423, 2026) | latent diffusion + injeksi regional / intrinsic albedo + shadow prior | – | GPU besar | tidak | paling realistis untuk pencahayaan kompleks + bayangan | sulit |
| P8 | **End-to-end generative composition**: Paste2Place (arXiv 2611.09387), ASAP (arXiv 2612.17929) | satu model memetakan "tempelan" → komposit realistis (harmonize + shadow) | – | GPU; ASAP klaim 0.98 s/inferensi | tidak | kualitas persepsi terbaik | sulit; menyembunyikan sub-tugas yang justru dinilai |

**Catatan penting dari literatur:** harmonization dan matting 2025–2026 sudah
didominasi diffusion/SAM, tetapi *benchmark*-nya pun mulai dipertanyakan
(arXiv 2610.25387 menemukan kebocoran foto antara train/test iHarmony4), jadi
angka benchmark tidak boleh dijadikan satu-satunya dasar pemilihan.

---

## 3. Kenapa P1+P2 yang dipakai (bukan P5/P6/P8)

Kriteria yang relevan untuk **rubrik tugas ini**, bukan untuk menulis paper:

| Kriteria | Bobot efek | P1+P2 | P5 (SAM) | P6 (diffusion) | P8 (end-to-end) |
|---|---|---|---|---|---|
| Live demo unseen input (K1, **50%**) | pipeline harus jalan di laptop dosen, argumen path | ✅ | ⚠️ butuh bobot+GPU | ❌ | ❌ |
| Bisa menjelaskan baris kode (gate K4) | 10% + gating | ✅ | ⚠️ | ❌ | ❌ |
| Metode wajib sesuai NRP (K4) | closed-form + MIXED_CLONE **wajib** | ✅ | ❌ (tidak closed-form) | ❌ | ❌ |
| Reproducible 1 perintah, tanpa unduh bobot | K4 | ✅ | ❌ | ❌ | ❌ |
| Kualitas di tepi halus | K2 | ✅ | ✅ | ✅ | ✅ |
| Bisa mengukur SAD/MSE di unknown region | K2 | ✅ (trimap sendiri) | ⚠️ (tidak ada trimap) | ⚠️ | ❌ |

Kesimpulan: **metode wajib tugas memaksa pipeline klasik**, dan justru pipeline
klasik yang paling kuat di rubrik (demo 50% + explainability). Model 2024–2026
tetap dibahas sebagai pembanding di slide. Satu model 2023 (ViTMatte) disediakan
sebagai **pembanding alpha opsional** (`--deep`), bukan pengganti pipeline.

Yang **tetap diambil** dari literatur modern:

1. **Foreground estimation sebelum compositing** (P2). Ini yang membedakan hasil
   "tempelan" vs "menyatu": piksel semi-transparan masih membawa warna background
   asal. Implementasi: `pymatting.estimate_foreground_ml` (Germer et al. 2020).
2. **Trimap adaptif**: lebar unknown band diperlakukan sebagai parameter yang
   di-ablation, bukan angka ajaib.
3. **Kesadaran bahwa Poisson kehilangan komponen DC** — karakteristik persamaan
   Poisson (hanya gradien yang dibatasi). Ini alasan varian `poisson_dc_harm`
   (koreksi offset bertahap) disediakan sebagai usulan perbaikan, sekaligus alasan
   varian `poisson_normal_harm` ikut diukur: DC hilang di kedua mode, bukan hanya
   di MIXED_CLONE.
4. **Harmonization global Lab punya batas**: pencocokan mean+std penuh
   menggeser warna objek ke warna background (albedo vs iluminasi bercampur).
   Karena itu kekuatan harmonization jadi parameter + bahan analisis.

---

## 4. Pipeline final yang diimplementasikan

```
FG (foto) ──► [mask/trimap sendiri] ──► closed-form matting ──► alpha
                                                   │
                                                   └─► foreground estimation (ML)
                                                            │
BG (foto) ────────────────────────────► placement (scale/offset) ──► harmonization Lab (mean+std, strength s)
                                                            │
                                    ┌───────────────────────┴───────────────────────┐
                                    ▼                                               ▼
                        alpha blending + feathering                  Poisson MIXED_CLONE (openCV)
                                    │                                               │
                                    └──────────────► metrik: SAD/MSE alpha, PSNR/SSIM/LPIPS, ΔLab, waktu
```

Varian yang selalu dihasilkan `run_all.py` (untuk memisahkan efek tiap komponen):

| Label | Isi | Gunanya |
|---|---|---|
| `feather` | alpha+feather, **tanpa** harmonization | baseline tugas |
| `feather_harm` | + harmonization Lab | efek harmonization |
| `poisson` | MIXED_CLONE, tanpa harmonization | efek blending murni |
| `poisson_harm` | MIXED_CLONE + harmonization | **metode wajib lengkap** |
| `poisson_normal_harm` | NORMAL_CLONE + harmonization | pembanding mode clone (uji klaim "DC hilang di semua mode") |
| `poisson_dc_harm` | MIXED_CLONE + harmonization + koreksi DC | usulan perbaikan (bahan diskusi) |

---

## 5. Pembanding eksternal yang benar-benar disediakan (`ext_`)

Bukan rencana di slide: pembanding opsional ini tidak termasuk pipeline wajib notebook.
dan flag `--deep` (default **mati**).

| Pilihan | Model | Peran |
|---|---|---|
| `--deep vitmatte` | ViTMatte-B (`hustvl/vitmatte-base-composition-1k`, ~100M) | pembanding alpha utama |
| `--deep vitmatte-small` | ViTMatte-S (`hustvl/vitmatte-small-composition-1k`) | alternatif ringan |

Cara kerjanya:

1. Trimap yang dipakai adalah **trimap buatan sendiri** (hasil `band` atau file
   `data/trimaps/`), bukan trimap model. Jadi deliverable D3=0 tetap utuh.
2. Satu forward per pasangan; alpha hasil model dibandingkan dengan closed-form
   pada **region unknown yang sama** (`sad_cf` vs `sad_deep`, `mse_*`, `mae01_*`).
3. Hasil masuk `outputs/tables/deep_comparison.csv` dan
   `outputs/pairs/<nama>/alpha_compare.png`; **tidak** masuk tabel utama dan
   **tidak** masuk ablation.
4. Composite utama tetap dihitung dari alpha closed-form. Composite berbasis
   alpha deep sengaja tidak dibuat supaya metode wajib tidak tercampur.

Yang **belum** diimplementasikan dan tetap hanya dibahas di slide:
MODNet (khusus potret), MEMatte (butuh memori besar), SAMA/SAM2Matting
(prompt-based), dan diffusion matting/harmonization 2026. Alasan tidak dipakai:
butuh bobot besar, sulit dijelaskan baris-per-baris, dan tidak menambah nilai
pada rubrik yang menilai metode wajib + reproducibility.

---

## 6. Referensi

**Klasik**
- Levin, Lischinski, Weiss. *A Closed-Form Solution to Natural Image Matting*. IEEE PAMI 30(2), 2008.
- Pérez, Gangnet, Blake. *Poisson Image Editing*. ACM SIGGRAPH 2003.
- Reinhard et al. *Color Transfer between Images*. IEEE CG&A 2001.
- Germer et al. *PyMatting: A Python Library for Alpha Matting*. JOSS 5(54), 2020.
- Germer et al. *Fast Multi-Level Foreground Estimation*. arXiv:2006.14970, 2020.

**Pembanding yang dipakai (`--deep`)**
- Yao, Wang, Yang, Wang. *ViTMatte: Boosting Image Matting with Pretrained Plain Vision Transformers*. arXiv:2305.15272, 2023.

**Matting 2024–2026**
- Lin et al. *Memory Efficient Matting with Adaptive Token Routing (MEMatte)*. arXiv:2412.10702, 2024.
- Fan et al. *Segment and Matte Anything in a Unified Model (SAMA)*. arXiv:2601.12147, AAAI 2026.
- Shen et al. *SAM2Matting: Generalized Image and Video Matting*. arXiv:2606.27339, ECCV 2026.
- Ren et al. *RenderMatte*. arXiv:2608.08487, 2026.
- Yang et al. *PixelMatte: High-Fidelity Image Matting with Pixel-Space Diffusion Transformers*. arXiv:2611.34929, 2026.
- Wang et al. *X-Matte: VAE-Free Pixel-Space Flow Matching for Single-Step Image Matting*. arXiv:2611.33874, 2026.
- Yang et al. *MatAnyone 2*. arXiv:2512.11782, CVPR 2026.
- Yu et al. *OmniAlpha*. arXiv:2511.20211, 2025.

**Harmonization & compositing 2025–2026**
- Zhang et al. *Region-to-Region: Enhancing Generative Image Harmonization with Adaptive Regional Injection (R2R)*. arXiv:2508.09746, 2025.
- Zheng et al. *iPAD: Intrinsic Harmonization with Physically Anchored Diffusion*. arXiv:2612.03423, 2026.
- Li et al. *Paste2Place: Physics-Guided One-Step Image Composition*. arXiv:2611.09387, 2026.
- Kim et al. *Fast Cross-Domain Image Composition via One-Step Inversion (ASAP)*. arXiv:2612.17929, 2026.
- Buljić, Muminović. *Only Means Only: what a harmonization benchmark score averages over*. arXiv:2610.25387, 2026.
