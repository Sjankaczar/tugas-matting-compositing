# Ringkasan Materi Image Matting, Compositing, Inpainting, dan Tugas CPMK 4

> Ringkasan ini menggabungkan materi perkuliahan *Image Matting and Compositing* dan *Image Inpainting* dengan spesifikasi Tugas CPMK 4. Rangkuman mempertahankan istilah teknis, alur metode, evaluasi, dan seluruh ketentuan tugas yang menentukan pekerjaan.

## 1. Gambaran CPMK 4

CPMK 4 menargetkan kemampuan menerapkan teknik *computational photography*, khususnya **image matting & compositing** dan **image inpainting**. Tugas dikerjakan **secara individu**. Kombinasi track dan metode ditentukan oleh tiga digit terakhir NRP; pekerjaan harus diterapkan pada foto yang dibuat sendiri, dievaluasi, dapat direproduksi, dan siap didemokan pada input baru.

Sub-CPMK yang dinilai:

- **4.1** Menerapkan persamaan compositing dan metode matting.
- **4.2** Menerapkan dan membandingkan blending dan harmonization.
- **4.3** Menerapkan inpainting klasik dan deep learning serta menganalisis pengaruh desain loss.
- **4.4** Mengevaluasi hasil secara kuantitatif dan kualitatif, termasuk kasus gagal dan etika.

## 2. Image matting dan compositing

### 2.1 Tujuan dan persamaan dasar

**Image compositing** menggabungkan foreground dari sebuah citra dengan background dari citra lain agar hasilnya tampak sebagai satu foto yang masuk akal. Dalam model alpha matting, sebuah piksel citra diamati sebagai campuran foreground dan background:

\[
I = \alpha F + (1-\alpha)B
\]

dengan `I` citra hasil/teramati, `F` warna foreground, `B` warna background, dan `α` opasitas foreground pada rentang 0–1. `α=1` berarti piksel sepenuhnya foreground, `α=0` sepenuhnya background, dan nilai di antaranya menunjukkan piksel campuran (misalnya rambut atau tepi transparan). **Matting** memperkirakan alpha matte dan warna foreground; **compositing** menggunakan foreground/matte itu untuk membentuk citra gabungan.

Aplikasi compositing yang disebut dalam materi: mengganti background swafoto; ruang konferensi/kartu virtual; karya visual imajinatif; penyisipan produk dan logo pada iklan; *virtual try-on* dan dekorasi rumah virtual; serta pembuatan citra komposit sintetis yang distribusinya mendekati citra nyata untuk augmentasi data deteksi objek dan segmentasi instance.

### 2.2 Tantangan dan sub-tugas compositing

Hasil gabungan dapat terasa tidak realistis akibat:

- **Ketidakselarasan tampilan (appearance)**, misalnya perbedaan pencahayaan.
- **Ketidakselarasan geometri**, misalnya ukuran objek yang tidak wajar.
- **Ketidakselarasan semantik**, yakni objek tidak sesuai konteks adegan.

Pipeline dibagi menjadi empat sub-tugas yang saling melengkapi:

1. **Object placement**: menentukan posisi, ukuran, dan bentuk foreground yang sesuai dengan adegan.
2. **Image blending**: memperbaiki batas foreground-background agar tidak tampak ditempel; hasil segmentasi/matting yang bising atau bergerigi dapat menimbulkan perubahan intensitas mendadak.
3. **Image harmonization**: menyesuaikan tampilan/pencahayaan foreground dengan background.
4. **Shadow generation**: membuat bayangan foreground yang masuk akal menurut pencahayaan background.

### 2.3 Object placement

Placement yang buruk dapat berupa ukuran tidak sesuai, oklusi yang tidak masuk akal, objek tampak melayang, posisi tidak sesuai makna adegan, atau perspektif yang tidak konsisten.

Pendekatan **category-specific** menggunakan kategori objek dan background:

- Generatif: menghasilkan bounding box yang masuk akal (lokasi `(x,y)` dan skala `(w,h)`).
- Diskriminatif lambat: menerima kategori, bounding box, dan background lalu memberi skor kewajaran.
- Diskriminatif cepat: menggunakan *sliding window* pada feature map untuk menghasilkan skor bagi banyak bounding box.

Pendekatan **instance-specific** mempertimbangkan foreground dan mask objek tertentu:

- Generatif: dari foreground, mask, dan background menghasilkan lokasi/skala penempatan.
- Diskriminatif lambat: memberi skor pada citra komposit dan mask foreground komposit.
- Diskriminatif cepat: menghasilkan peta skor kewajaran untuk seluruh lokasi dari foreground, mask, dan background.

Dataset **OPA (Object Placement Assessment)** berisi 73.470 citra komposit dengan label kewajaran biner. Citra dibentuk dari foreground dan background COCO lalu kewajarannya dilabeli manual. Dalam hasil yang ditampilkan materi, metode diskriminatif umumnya lebih baik daripada generatif; salah satu penjelasan yang diajukan adalah anotasi komposit dipakai untuk memperbarui discriminator, tetapi belum dimanfaatkan sepenuhnya untuk melatih generator. Metode diskriminatif pun masih gagal pada oklusi dan adegan kompleks.

### 2.4 Image blending

Blending menyamarkan batas yang tidak alami dan membantu ketika hasil ekstraksi foreground memiliki tepi kasar atau matte kurang sempurna.

**Metode tradisional:**

- **Alpha blending**: memberi nilai alpha pada piksel batas untuk menentukan kontribusi warna foreground/background. Sederhana dan cepat, tetapi alpha batas dapat perlu ditentukan manual; detail halus bisa kabur dan dapat timbul *ghosting*.
- **Laplacian pyramid blending**: membangun piramida Laplacian multiskala untuk dua citra, melakukan alpha blending di setiap skala, lalu menjumlahkan hasil antar-skala.
- **Poisson blending**: menjaga konsistensi domain gradien dengan memakai gradien sumber foreground dan mempropagasikannya dari piksel batas di background. Umumnya lebih menyenangkan daripada alpha blending sederhana, tetapi penyelesaian persamaan Poisson memakan waktu.

**Metode deep learning / learnable blending:** jaringan menerima pasangan foreground-background (dengan encoder terpisah untuk fitur multiskala) atau citra foreground, background, dan mask tidak sempurna. Model terlatih dapat memperbaiki mask yang tidak sempurna sekaligus menghasilkan sambungan lebih alami.

### 2.5 Image harmonization

Foreground dan background bisa berasal dari cuaca, musim, waktu, atau pengaturan kamera yang berbeda. **Harmonization** menyesuaikan tampilan foreground menurut background komposit agar pencahayaan/warna tampak kompatibel. Materi membagi metode menjadi:

- **Rendering-based**: terkait relighting. Memperkirakan kondisi cahaya, sifat material, dan geometri 3D secara eksplisit, lalu merender ulang. Informasi supervisi tersebut sulit dan mahal didapat; asumsi tentang sumber cahaya juga dapat membatasi generalisasi pada adegan nyata yang kompleks.
- **Non-rendering-based**: metode tradisional awal mentransformasikan warna agar statistik warna tingkat rendah foreground cocok dengan background. Metode deep learning awal berusaha membuat hasil harmonisasi tak terbedakan dari foto nyata. Dataset berpasangan kemudian memungkinkan supervisi berpasangan.

Harmonization berbeda dari *photorealistic style transfer*: harmonization mengubah **foreground pada lokasi tertentu** dengan mempertimbangkan sifat lokal dan bertujuan menyamakan statistik pencahayaan seolah objek dipotret di kondisi cahaya background. Style transfer mengubah keseluruhan citra menurut citra referensi, dan definisi “style”-nya lebih bergantung pada loss yang dipakai.

### 2.6 Shadow generation dan generative composition

Harmonization saja tidak memperhitungkan dampak objek pada background seperti bayangan dan pantulan. Tanpa bayangan, objek dapat tampak melayang. Shadow generation menargetkan bayangan yang masuk akal sesuai informasi pencahayaan background.

- **Rendering-based** memerlukan/ memperkirakan geometri adegan dan objek serta pencahayaan. Pendekatan dapat merender bayangan dari geometri; ada metode yang memperkirakan informasi seperti tinggi piksel dan menggabungkannya dengan pencahayaan yang ditentukan pengguna.
- **Non-rendering-based** memperlakukan tugas sebagai translasi citra: dari komposit tanpa bayangan menjadi citra target dengan bayangan. ShadowGAN, misalnya, memakai conditional GAN dengan reconstruction loss serta local dan global adversarial loss. Metode dapat bekerja pada kondisi sederhana, namun sering gagal pada adegan/pencahayaan kompleks. Evaluasi di DESOBA menunjukkan tugas ini sulit; SGDiffusion ditampilkan paling kompetitif dan mampu menangani bentuk rumit, sedangkan metode lain dapat menghasilkan bentuk bayangan tidak realistis atau bahkan tanpa bayangan.

**Generative composition** menggabungkan beberapa sub-tugas (misalnya blending, harmonization, shadow generation) dalam satu model. Pendekatannya:

- **Token-to-object**: *fine-tuning* diffusion model pretrained pada beberapa gambar referensi subjek agar token langka merujuk subjek tersebut; mendukung banyak referensi, tetapi fine-tuning per subjek memakan waktu.
- **Object-to-object**: melatih diffusion model pada banyak pasangan foreground-background agar dapat menerima pasangan baru saat inferensi tanpa fine-tuning per subjek.

Variasi hasil dapat mengubah illumination dan pose: `(0,0)` hanya blending, `(1,0)` harmonization, `(0,1)` penyesuaian pose, `(1,1)` penyesuaian keduanya. Model generatif berpotensi memberi komposit berkualitas tinggi dan menangani perubahan sudut pandang besar, tetapi kasus sulit masih dapat kehilangan detail foreground atau menghasilkan artefak.

## 3. Image inpainting

### 3.1 Definisi dan kegunaan

**Image inpainting** mengisi wilayah citra statis yang hilang atau dihapus. Kegunaan yang disebut: restorasi foto lama, menghapus objek, serta mengisi bagian kosong. Masukan umumnya citra yang ditutupi mask; keluaran adalah perkiraan isi wilayah hilang yang selaras secara visual dengan konteks.

### 3.2 Metode tradisional dan deep learning

- **Tradisional / copy-and-paste berbasis patch**: mencari patch paling mirip dari citra itu sendiri atau dataset sangat besar lalu menyalinnya ke wilayah hilang. Pencarian dapat lambat, metrik jarak sering dirancang manual, dan generalisasi/efisiensi masih menjadi tantangan.
- **Deep learning**: materi memperkenalkan GAN untuk menghasilkan isi yang tampak meyakinkan. Generator mengisi bagian yang hilang; discriminator membedakan citra hasil pengisian dari citra nyata yang utuh. Generator belajar membuat hasil yang sulit dibedakan oleh discriminator.

### 3.3 Context Encoders

**Context Encoders** melatih CNN untuk memprediksi piksel yang hilang. Arsitekturnya berupa autoencoder/hourglass: encoder mengekstraksi fitur dari citra bermask, decoder memetakan kembali ke citra berukuran sama. Channel-wise fully connected layer ditempatkan antara fitur encoder dan decoder untuk memperoleh fitur semantik lebih baik.

- Encoder pada materi menggunakan arsitektur AlexNet.
- **Channel-wise FC** menghubungkan tiap channel secara independen. Untuk `m` feature map berukuran `n × n`, jumlah parameter pada lapisan yang dijelaskan berkurang dari `m²n⁴` menjadi `mn⁴`.
- Decoder membalik proses encoding.
- **Reconstruction loss**: jarak Euclidean antara piksel keluaran dan ground truth.
- **Adversarial loss**: discriminator menghasilkan nilai biner; 1 untuk citra nyata utuh dan 0 untuk citra hasil pengisian. Loss ini mendorong keluaran tampak realistis, sedangkan reconstruction loss mendorong kedekatan piksel dengan target.

Materi menyertakan hasil Context Encoders dan merujuk paper pengembangan lanjut pada `https://arxiv.org/pdf/1611.09969` sebagai latihan. Jadi, saat menganalisis hasil, perhatikan kompromi antara kedekatan rekonstruksi dan realisme yang didorong adversarial loss.

## 4. Penugasan wajib berdasarkan NRP

Gunakan **3 digit terakhir NRP** sebagai `D3 D2 D1` (digit ratusan, puluhan, satuan pada tiga digit terakhir).

### Langkah 1: track dari D1

- **D1 ganjil → Track M (Matting & Compositing)**: ekstraksi alpha matte; alpha blending dengan feathering sebagai baseline; harmonization dengan mencocokkan mean dan deviasi standar per kanal.
- **D1 genap → Track I (Inpainting)**: `cv2.inpaint` Telea sebagai baseline klasik; LaMa pretrained sebagai baseline deep learning.

### Langkah 2: metode pembanding wajib dari D2 mod 3

| `D2 mod 3` | Track M: metode blending kedua | Track I: metode ketiga |
|---|---|---|
| 0 (`D2=0,3,6,9`) | Laplacian pyramid blending, implementasi sendiri | Navier–Stokes (`cv2.INPAINT_NS`) |
| 1 (`D2=1,4,7`) | Poisson blending `cv2.NORMAL_CLONE` | Model deep inpainting kedua pilihan sendiri (contoh MAT atau diffusion inpainting); arsitektur wajib dijelaskan |
| 2 (`D2=2,5,8`) | Poisson blending `cv2.MIXED_CLONE` | Patch-based sederhana buatan sendiri: pencarian patch SSD dan pengisian dari tepi ke dalam |

### Langkah 3: variasi eksperimen dari D3

| Track | Kondisi | Variasi wajib |
|---|---|---|
| M | `D3 mod 2 = 0` | Closed-form matting (misalnya pymatting), dengan trimap buatan sendiri |
| M | `D3 mod 2 = 1` | Model matting pretrained (misalnya MODNet), dibandingkan dengan trimap manual pada minimal 1 foto |
| I | `D3 mod 3 = 0` | Mask persegi dengan rasio luas 10%, 25%, 40% |
| I | `D3 mod 3 = 1` | Mask goresan bebas tebal 5, 15, 30 piksel |
| I | `D3 mod 3 = 2` | Mask objek nyata (*object removal*) pada minimal 3 objek dengan ukuran berbeda |

Contoh perhitungan yang dicantumkan: NRP `5054231017` → D1=7 Track M, D2=1 → NORMAL_CLONE, D3=0 → closed-form matting; NRP `5054231086` → D1=6 Track I, D2=8 → patch-based sendiri, D3=0 → mask persegi 10/25/40%.

## 5. Data, evaluasi, dan reproducibility

### 5.1 Data personal

- Minimal **10 foto asli yang dipotret sendiri**, di kampus ITS dan/atau lingkungan pribadi.
- Setiap foto memiliki **satu frame pendamping** berisi kertas dengan NRP dan tanggal, di lokasi yang sama.
- Simpan file asli dengan EXIF utuh di `data/raw/`; jangan mengirim lewat aplikasi pesan yang dapat mengubah file/metadata.
- Jika orang lain terlihat, harus ada izin; tulis pernyataan izin di README.
- Data dari internet/dataset/AI hanya sebagai pembanding dan nama file diawali `ext_`.
- Untuk ground truth inpainting, rusak/tutupi foto utuh dengan mask; foto asli menjadi acuannya.

Kondisi sulit wajib:

- **Track M**: minimal 2 foto dengan tepi halus (rambut, bulu, kain tipis, atau daun); minimal 2 pasangan foreground-background dengan perbedaan pencahayaan nyata (dalam/luar, siang/malam).
- **Track I**: minimal 2 foto dengan area hilang di wilayah bertekstur (rumput, bata, kain bermotif); minimal 1 area hilang besar yang memotong struktur seperti garis atau tepi bangunan.

Skenario contoh: Track M dapat membuat virtual background dari kamar kos ke lokasi ITS, memadukan objek bertepi halus, atau komposit produk sambil menganalisis ketiadaan bayangan. Track I dapat menghapus papan nama/tempat sampah/kendaraan, membuat restorasi foto lama dengan merusak cetakan sendiri, atau menghapus orang dari foto keramaian dengan izin.

### 5.2 Metrik kuantitatif minimum

| Track | Pengukuran | Ground truth/acuan |
|---|---|---|
| M | SAD dan MSE alpha matte pada wilayah unknown | Anotasi manual teliti pada minimal 2 crop `200×200` piksel; dataset publik `ext_` boleh menjadi tambahan |
| M | PSNR, SSIM, LPIPS citra komposit | Minimal 1 foto acuan: objek yang sama benar-benar dipotret di lokasi target |
| M | Selisih statistik warna Lab foreground vs background sebelum/sesudah harmonization | Dihitung langsung dari citra |
| I | PSNR, SSIM, LPIPS di wilayah mask dan seluruh citra | Foto asli sebelum dimask |
| I | Waktu proses per citra (detik) dan perangkat | Diukur langsung |

Selain angka, tampilkan grid masukan, keluaran tiap metode, dan acuan; sertakan crop zoom wilayah kritis (tepi rambut/batas mask). Minta **minimal 5 responden** menilai hasil: urutan hasil diacak, pilih yang paling realistis, lalu laporkan jumlah suara.

Reproducibility: satu perintah `python run_all.py` harus membuat ulang seluruh tabel dan gambar dari `data/raw/`; tetapkan random seed; jangan commit bobot pretrained, cukup sertakan skrip pengunduhan.

### 5.3 Bukti proses dan analisis

Wajib ada:

- `LOGBOOK.md`: tanggal, hal yang dicoba, hasil singkat, keputusan berikutnya; harus sudah ada progres pada minggu berikutnya.
- `HIPOTESIS.md`: tulis **sebelum eksperimen**, metode mana diperkirakan unggul, pada kondisi apa, dan alasannya; bandingkan dengan hasil kemudian.
- **Minimal 3 kasus gagal**: gambar dan zoom, penyebab yang merujuk teori (contoh: ghosting, color bleeding, blur akibat L2, color line), serta usulan perbaikan.
- **Ablation**: ubah minimal 1 parameter dengan minimal 4 nilai; tampilkan grafik metrik dan interpretasinya.

## 6. AI, asesmen, dan deliverables

### 6.1 Kebijakan AI

AI boleh digunakan untuk membantu menulis/debug kode dan memahami materi, tetapi penggunaannya wajib dideklarasikan dan mahasiswa harus mampu menjelaskan serta mempertahankan seluruh pekerjaan saat demo. AI **dilarang** membuat foto data wajib, menulis analisis kasus gagal, atau menulis perbandingan hipotesis vs hasil.

Buat `AI_DECLARATION.md` dengan kolom: nama/versi alat; tujuan; prompt utama; bagian/file/baris yang dibantu; apa yang diubah sendiri dan alasannya. Sertakan minimal satu contoh saran AI yang salah/kurang tepat, cara mendeteksinya (tes, visualisasi, atau dokumentasi), dan cara memperbaikinya.

### 6.2 Demo dan penilaian

Demo langsung di hadapan dosen adalah bagian terbesar:

- **Live demo unseen input (±4 menit)**: dosen memberi citra dan mask baru; jalankan pipeline, ubah satu parameter atas permintaan, dan jelaskan dampaknya. Pipeline harus menerima path citra dan mask sebagai argumen.
- **Tanya jawab (±6 menit)**: jelaskan baris kode tertentu, pertanyaan “apa yang terjadi jika…”, serta kaitan dengan teori/paper.
- Jika mahasiswa tidak mampu menjelaskan kodenya sendiri saat demo, komponen implementasi dibatasi maksimal nilai **Cukup**.

Bobot rubrik:

| Kriteria | Bobot | Inti penilaian |
|---|---:|---|
| K1 Live demo unseen input | 50% | Pipeline berjalan pada input baru; prediksi dampak parameter; jawaban merujuk kode dan teori |
| K2 Analisis eksperimen data personal | 25% | Metrik lengkap; hipotesis vs hasil; ≥3 kasus gagal; ablation ≥4 nilai |
| K3 Bukti proses | 10% | Logbook minggu 16, hipotesis sebelum eksperimen, deklarasi AI |
| K4 Implementasi dan reproducibility | 10% | Metode wajib sesuai NRP; `run_all.py` mereproduksi semua hasil |
| K5 Video dan presentasi | 5% | Struktur/template diikuti; video memenuhi ketentuan |

Rubrik kinerja: nilai “Sangat Baik” berarti demo mandiri dengan prediksi dan penjelasan tepat; analisis lengkap dan tajam; bukti proses lengkap; seluruh metode wajib benar dan reproduksi berhasil; video/presentasi sesuai. Tingkat “Baik” mengizinkan kekurangan kecil; “Cukup” mencakup metrik/analisis sebagian atau reproduksi perlu perbaikan; “Kurang” mencakup gagal pada input baru/tidak dapat menjelaskan kode, data personal tidak sah atau tanpa analisis gagal, dan metode wajib yang hilang. Gating khusus: K1 “Kurang” membatasi K4 maksimal “Cukup”.

### 6.3 Berkas yang dikumpulkan

- **Repositori Git (tautan)**: `README.md` (cara menjalankan, penugasan NRP, izin foto), `requirements.txt`, `run_all.py`, `data/raw/` (10 foto + frame NRP + EXIF), `LOGBOOK.md`, `HIPOTESIS.md`, `AI_DECLARATION.md`.
- **Video demo (tautan)**: maksimal 8 menit; wajah dan suara tampil; rekaman layar menjalankan kode dari input sampai output; jelaskan satu fungsi inti baris demi baris.
- **Presentasi `.pptx` dan `.pdf`** memakai template `IF_PPT_Template_1`, struktur wajib:
  1. Judul topik, subjudul track, nama/NRP, Visi Komputer.
  2. Penugasan NRP: D1, D2, D3 dan metode wajib.
  3. Kolase 10 foto personal + frame NRP.
  4. Hipotesis dari `HIPOTESIS.md` + tanggal commit.
  5–6. Metode: teori, persamaan, pipeline.
  7–8. Perbandingan: tabel kuantitatif serta grid/crop kualitatif.
  9. Ablation: grafik dan interpretasi.
  10. Hipotesis vs hasil: benar/salah dan alasan.
  11–12. Minimal 3 kasus gagal: gambar, penyebab, perbaikan.
  13–14. Deklarasi AI; kesimpulan, etika, referensi.

**Tenggat di lembar tugas: 23 Desember 2026, pukul 23.59 WIB**, dikumpulkan di myITS Classroom.

## 7. Checklist inti untuk memulai

1. Hitung D1/D2/D3 dari tiga digit terakhir NRP dan tetapkan track/metode/variasi.
2. Potret 10 foto sendiri sesuai kondisi sulit track; buat frame NRP dan pertahankan EXIF.
3. Tulis serta commit `HIPOTESIS.md` sebelum eksperimen.
4. Mulai `LOGBOOK.md` dan `AI_DECLARATION.md`.
5. Bangun pipeline yang menerima path input/mask dan mampu mereproduksi tabel/gambar lewat `run_all.py`.
6. Kumpulkan metrik dan penilaian responden, ablation minimal empat nilai, serta tiga kasus gagal yang dianalisis sendiri.
7. Siapkan demo input baru, video, dan presentasi dengan template serta struktur wajib.

