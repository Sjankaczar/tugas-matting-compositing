# Naskah Presentasi PPT (Maksimal 5 Menit)

**Durasi sasaran:** 4 menit 45 detik sampai 5 menit, dengan tempo bicara wajar.  
**Struktur:** 14 slide sesuai `docs/DRAFT_PPT.md`.  
**Catatan:** bagian bertanda `[ISI SENDIRI]` harus diisi memakai analisis penulis. Ketentuan tugas melarang AI menulis analisis kasus gagal dan perbandingan hipotesis dengan hasil.

---

## Slide 1 — Judul | 0:00–0:12

“Selamat pagi. Saya Rafli, NRP 5054241025. Presentasi ini membahas image matting dan compositing: bagaimana memisahkan objek dari foto lalu menempelkannya ke latar lain agar hasilnya terlihat wajar.”

## Slide 2 — Penugasan NRP | 0:12–0:27

“Tiga digit terakhir NRP saya adalah 025. D1 sama dengan 5, jadi saya mendapat Track M. D2 sama dengan 2 mewajibkan Poisson `MIXED_CLONE`, sedangkan D3 sama dengan 0 mewajibkan closed-form matting dengan trimap buatan sendiri.”

## Slide 3 — Data personal | 0:27–0:42

“Saya mengambil sepuluh foto sendiri dan menyimpan frame pendamping NRP. Empat pasangan inti dipakai untuk perbandingan dan survei. Ada satu pasangan tambahan di notebook untuk melihat perilaku metode pada objek putih di latar paving.”

## Slide 4 — Hipotesis awal | 0:42–0:58

“Hipotesis ditulis sebelum eksperimen. Saya menguji pengaruh harmonisasi, lebar unknown band, feathering, dan Poisson terhadap alpha matte serta hasil komposit. Di slide berikutnya saya ringkas metode, lalu membandingkan prediksi dengan data.”

## Slide 5–6 — Teori dan pipeline | 0:58–1:38

“Model matting memakai persamaan citra sebagai campuran foreground dan background berbobot alpha. Trimap menetapkan piksel yang pasti foreground, pasti background, dan unknown. Closed-form matting menghitung alpha di wilayah unknown. Setelah foreground diperkirakan, saya menempatkannya pada latar, menerapkan feathering dan harmonisasi Lab, lalu membandingkannya dengan Poisson `MIXED_CLONE`. Dengan begitu tiap tahap punya fungsi yang bisa diperiksa terpisah.”

## Slide 7–8 — Hasil kuantitatif, visual, dan survei | 1:38–2:23

“Evaluasi alpha tersedia untuk anggrek dan kemoceng, karena dua pasangan ini memiliki ground truth alpha pada crop. Referensi komposit tersedia untuk kotak kayu dan kotak besi. Pada dua pasangan ber-referensi, tabel menunjukkan `feather_harm` memperoleh PSNR dan SSIM tertinggi di antara metode yang dibandingkan. Survei melibatkan lima responden dan empat kartu, total dua puluh suara: `feather` mendapat sebelas, `feather_harm` enam, dan `poisson_harm` tiga. Grid visual membantu melihat detail yang tidak dirangkum oleh angka.”

## Slide 9 — Ablation | 2:23–2:58

“Grafik ini merangkum tiga ablation. Saat band bertambah dari 3 ke 31 piksel, MAE turun dari 0,1625 ke 0,1097 pada anggrek, dan dari 0,2596 ke 0,1557 pada kemoceng; waktunya meningkat hingga 15,80 dan 5,38 detik. Ketajaman tepi menurun saat sigma feather naik. Strength harmonisasi yang lebih tinggi juga menurunkan jarak mean Lab. Hasil ini perlu dibaca bersama kualitas visual dan keterbatasan ground truth.”

## Slide 10 — Hipotesis vs hasil | 2:58–3:18

“Di sini saya menilai setiap hipotesis berdasarkan tabel dan visual. [ISI SENDIRI: sebutkan status H1 sampai H6 sesuai analisis yang kamu tulis, lalu beri satu alasan berbasis hasil untuk hipotesis yang paling penting.]”

## Slide 11–12 — Tiga kasus gagal | 3:18–4:08

“Saya menampilkan tiga kasus gagal: earbuds pada paving, anggrek pada bata, dan kotak kayu. [ISI SENDIRI untuk tiap kasus: tunjukkan artefak pada zoom, jelaskan penyebabnya dengan konsep teori, lalu sebutkan perubahan yang dicoba dan hasilnya. Batasi tiap kasus sekitar 15 detik.] Ketiga contoh ini menunjukkan bahwa satu metode tidak selalu cocok untuk semua objek dan latar.”

## Slide 13 — Deklarasi AI dan etika | 4:08–4:28

“AI membantu debugging dan penyusunan sebagian materi, termasuk grafik ablation dari angka notebook yang sudah tersimpan. Saya mencatat alat, bagian yang dibantu, dan cara verifikasinya di `AI_DECLARATION.md`. Foto wajib saya ambil sendiri dan tidak dibuat dengan AI. Penggunaan foto orang mengikuti izin dan ketentuan yang dicatat.”

## Slide 14 — Kesimpulan dan referensi | 4:28–5:00

“Kesimpulan saya: pipeline menjalankan metode wajib untuk NRP ini. Pada dua pasangan dengan referensi, `feather_harm` mendapat skor PSNR dan SSIM tertinggi; survei secara keseluruhan paling banyak memilih `feather`. Hasil tetap terbatas pada jumlah foto, dua referensi komposit, dan lima responden. Referensi teori matting, Poisson editing, PyMatting, dan color transfer saya cantumkan di slide ini. Terima kasih.”

---

## Pengingat latihan

- Latih dengan timer dan potong detail teori jika melewati 5 menit.
- Ganti semua `[ISI SENDIRI]` dengan analisis yang ditulis sendiri sebelum presentasi.
- Jangan membacakan tabel baris demi baris; tunjukkan satu pola utama dan satu batasan.
- Pastikan grafik slide 9 sudah disalin dari `outputs/ablation_summary.png` ke deck.
