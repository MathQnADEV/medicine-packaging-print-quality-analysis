# Deteksi Keaslian Kemasan Obat Berbasis Template Matching dan Analisis Kualitas Cetak pada Citra Kamera Smartphone

Tugas Besar mata kuliah Pengolahan Citra Digital 2026, Kelompok 10.

Repositori ini berisi notebook `eksperimen_PCD.ipynb`, yaitu program lengkap untuk eksperimen pada artikel kelompok. Isi notebook disusun mengikuti urutan tahapan penelitian pada artikel (Gambar 1, Subbab 2.1), dan setiap sel kode diikuti penjelasan tentang apa yang dilakukan program dan arti hasilnya.

## Deskripsi

Penelitian ini memeriksa apakah sebuah foto kemasan strip Panadol Extra yang diambil dengan kamera smartphone berasal dari kemasan asli atau kemasan palsu. Kemasan palsu disimulasikan dengan cara memindai kemasan asli lalu mencetaknya ulang. Pemeriksaan dilakukan dengan teknik pengolahan citra klasik (tanpa deep learning) dan cukup dijalankan di laptop dengan spesifikasi rendah ke menengah.

Alur utamanya adalah sebagai berikut.

1. **Segmentasi dan lokalisasi.** Kemasan dipisahkan dari latar dengan metode Otsu pada kanal a\* (ruang warna CIE L\*a\*b\*), lalu dicari empat sudutnya.
2. **Penyelarasan.** Kemasan diluruskan ke kanvas 860 × 400 piksel dengan transformasi perspektif, dipilih arah 0° atau 180°, lalu sisa pergeserannya dikoreksi dengan phase correlation sehingga bisa dibandingkan piksel demi piksel dengan template kemasan asli.
3. **Penilaian keaslian** dengan tiga metode:

| Metode    | Isi                                                                                                                                                                                                                                   | Keputusan                  |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| Baseline  | SSIM citra keabuan terhadap template                                                                                                                                                                                                  | SSIM ≥ τ → asli            |
| Variasi 1 | Lima fitur kualitas cetak: SSIM, selisih kerapatan tepi Canny, jarak tekstur GLCM, selisih warna ΔE (CIE76), dan selisih energi frekuensi tinggi FFT. Kelimanya dinormalisasi min-max lalu dirata-ratakan menjadi **Indeks Keaslian** | Indeks Keaslian ≥ τ → asli |
| Variasi 2 | Sama dengan Variasi 1, ditambah normalisasi pencahayaan gray-world dan CLAHE sebelum fitur dihitung                                                                                                                                   | Indeks Keaslian ≥ τ → asli |

Ambang τ dan batas min-max hanya ditentukan dari data tuning, lalu dikunci sebelum data uji dipakai. Kinerja diukur dengan akurasi, presisi, recall, F1, FRR, dan AUC (kelas palsu sebagai positif), dan perbedaan antarmetode diuji dengan bootstrap klaster 2.000 kali.

### Ringkasan hasil

Dari 169 citra uji yang berhasil diselaraskan (85 asli, 84 palsu):

| Metode    | τ     | Akurasi | F1    | FRR   | AUC   |
| --------- | ----- | ------- | ----- | ----- | ----- |
| Baseline  | 0,639 | 0,544   | 0,680 | 0,882 | 0,277 |
| Variasi 1 | 0,546 | 0,663   | 0,744 | 0,659 | 0,612 |
| Variasi 2 | 0,477 | 0,675   | 0,744 | 0,600 | 0,594 |

H1 (Variasi 1 lebih baik dari Baseline) dan H2 (Variasi 2 menurunkan FRR dibanding Variasi 1) diterima. Fitur terkuat adalah tekstur GLCM (AUC 0,830). FRR masih tinggi, sehingga metode ini lebih cocok sebagai penyaring awal.

## Dataset

Dataset ada di link dibawah dengan size sekitar 2,6 GB. Setelah diekstrak, isinya sebagai berikut.
[![Download Dataset](<https://img.shields.io/badge/Google%20Drive-Dataset.zip%20(2.67%20GB)-blue?logo=googledrive>)](https://drive.google.com/drive/folders/1piomZ-dh4gPex-DSBxkK_nHjIM5AueMX)

```
Dataset/
├── dariGdrive/
│   ├── dataset/              <- data primer yang dipakai notebook
│   │   ├── asli/             630 foto kemasan asli
│   │   └── palsu/            328 foto kemasan palsu (pindai lalu cetak ulang)
│   └── dataset_clean/        versi lama hasil hapus duplikat, TIDAK dipakai notebook
│       ├── asli/             1.271 foto
│       └── palsu/            645 foto
└── drugs_data/               <- data sekunder (Kaggle)
    ├── data.yaml
    ├── Readme.txt
    └── content/data/
        ├── train/            656 gambar + 656 label YOLO
        └── validation/       164 gambar + 164 label YOLO
```

### Data primer (`Dataset/dariGdrive/dataset`)

Foto strip Panadol Extra yang dipotret pada 22, 26, dan 27 Juni 2026 dengan latar, jarak, sudut, dan pencahayaan yang beragam, termasuk sesi malam. Jumlahnya **958 citra (630 asli, 328 palsu)**. Berdasarkan pola nama berkas, sumber fotonya terbagi menjadi kamera HP langsung (667 citra), kiriman WhatsApp dengan nama acak UUID (228), webcam (8), dan sumber lain yang nama berkasnya sudah diganti manual (55).

Notebook menyeleksi data primer seperti Tabel 1 artikel:

| Keterangan                            | Asli    | Palsu   | Jumlah  |
| ------------------------------------- | ------- | ------- | ------- |
| Citra terkumpul                       | 630     | 328     | 958     |
| Sisi belakang (dikeluarkan)           | 84      | 33      | 117     |
| Template dan salinannya (dikeluarkan) | 2       | 0       | 2       |
| **Citra dinilai**                     | **544** | **295** | **839** |

Citra yang dinilai lalu dibagi per kelompok rentetan dan distratifikasi per sesi pemotretan (benih acak 42):

| Bagian    | Asli    | Palsu   | Jumlah  | Kelompok | Selaras (asli / palsu) |
| --------- | ------- | ------- | ------- | -------- | ---------------------- |
| Tuning    | 224     | 129     | 353     | 98       | 106 (69 / 37)          |
| Uji       | 320     | 166     | 486     | 181      | 169 (85 / 84)          |
| **Total** | **544** | **295** | **839** | **279**  | **275 (154 / 121)**    |

### Data sekunder (`Dataset/drugs_data`)

Dataset Kaggle "Drug Detection Dataset 7 Classes" (lisensi CC0) berisi 820 foto berlabel kotak YOLO untuk tujuh kelas obat: Antangin, Betadine, Decolsin, Konidin, Panadol, Promag, dan VitaminC. Sebanyak 448 citra memuat Panadol. Karena tidak punya label asli atau palsu, data ini hanya dipakai untuk mengukur ketepatan lokalisasi kemasan dengan IoU (hasilnya IoU rata-rata 0,844).

## Panduan Menjalankan

### 1. Kebutuhan

- Python 3.10 atau lebih baru (notebook diuji dengan Python 3.14)
- Jupyter Notebook, JupyterLab, atau VS Code dengan ekstensi Jupyter
- Library: OpenCV, NumPy, pandas, Matplotlib, dan Pillow

Pasang library dengan:

```bash
pip install opencv-python numpy pandas matplotlib pillow jupyter
```

Versi yang dipakai saat eksperimen: OpenCV 5.0.0, NumPy 2.4.6, pandas 3.0.3. Tidak perlu GPU.

### 2. Susun folder

Ekstrak `Dataset.zip` di folder utama proyek (folder induk dari folder `program`), sehingga susunannya menjadi:

```
UAS/
├── Dataset/                      <- hasil ekstrak Dataset.zip
│   ├── dariGdrive/dataset/...
│   └── drugs_data/...
├── program/
│   ├── eksperimen_PCD.ipynb
│   └── README.md
└── hasil_notebook_artikel/       <- dibuat otomatis oleh notebook
```

Isi zip sudah diawali folder `Dataset/`, jadi cukup pilih "Extract Here" di folder `UAS`. Notebook mencari folder `Dataset` di folder kerja saat ini atau satu tingkat di atasnya, jadi notebook bisa dibuka dari folder `program` maupun dari folder `UAS`. Nama folder di dalam `Dataset` jangan diubah.

### 3. Jalankan notebook

1. Buka `eksperimen_PCD.ipynb`.
2. Pilih **Run All** (atau jalankan sel satu per satu dari atas).
3. Sel pertama mencetak lokasi folder proyek dan versi library. Pastikan folder yang tercetak adalah folder yang berisi `Dataset`.

Waktu jalan di laptop kelompok (Windows 11, 12 inti CPU, tanpa GPU): audit 958 foto sekitar 1 menit, pemrosesan 839 citra sekitar 74 detik (0,09 detik per citra), ditambah pengukuran IoU pada data Kaggle.

### 4. Parameter penting

Semua parameter dikumpulkan di sel "Persiapan: Library dan Parameter". Yang paling sering perlu diubah:

| Parameter       | Nilai                     | Fungsi                                                                                                                                                    |
| --------------- | ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `HITUNG_ULANG`  | `False`                   | Jika `False`, hasil pengukuran yang sudah tersimpan di CSV dipakai ulang supaya run berikutnya cepat. Ubah ke `True` untuk menghitung semuanya dari awal. |
| `BATAS_DETIK`   | `None`                    | `None` berarti jalan sampai selesai. Jika diisi angka (detik), proses berhenti sementara dan dilanjutkan pada run berikutnya.                             |
| `SEED`          | `42`                      | Benih acak pembagian data dan bootstrap. Jangan diubah agar angka sama dengan artikel.                                                                    |
| `PORSI_TUNING`  | `0.30`                    | Porsi data tuning.                                                                                                                                        |
| `FILE_TEMPLATE` | `IMG_20260622_091723.jpg` | Foto asli yang dijadikan template.                                                                                                                        |

Parameter lain (ukuran kanvas, ambang Canny, tingkat GLCM, r₀ FFT, CLAHE, dan sebagainya) sudah disamakan dengan artikel.

### 5. Hasil

Semua keluaran disimpan ke folder `hasil_notebook_artikel/`:

- `tabel/` berisi CSV, antara lain `tabel1_komposisi_data.csv`, `tabel2_pembagian_data.csv`, `tabel4_gagal_selaras.csv`, `tabel5_kinerja_klasifikasi.csv`, `tabel6_uji_hipotesis.csv`, `tabel7_auc_per_fitur.csv`, `tabel7_waktu_komputasi.csv`, `ringkasan_eksperimen.csv`, dan hasil per citra (`hasil_per_citra_lengkap.csv`). Nomor tabel mengikuti nomor tabel di artikel.
- `gambar/` berisi gambar untuk artikel, misalnya contoh data, penyelarasan, confusion matrix dan ROC, sebaran fitur, serta contoh hasil benar dan salah.
- `selaras/asli` dan `selaras/palsu` berisi citra kemasan yang sudah diselaraskan.
- `template.png` adalah template kemasan asli.

## Struktur Notebook

| Bagian    | Isi                                                                                                                                                                                                        | Subbab artikel |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| Persiapan | Library, lokasi folder, dan semua parameter                                                                                                                                                                |                |
| Tahap 1   | Akuisisi dan audit data: daftar berkas, audit kualitas, sisi kemasan, kelompok rentetan, seleksi citra (Tabel 1), contoh citra                                                                             | 2.2            |
| Tahap 2   | Pembagian data tuning dan uji per kelompok rentetan, distratifikasi per sesi                                                                                                                               | 2.3            |
| Tahap 3   | Pemrosesan citra: prapemrosesan, segmentasi Otsu kanal a\*, lokalisasi, template, penyelarasan, Baseline, lima fitur Variasi 1, Variasi 2, lalu dijalankan pada seluruh citra                              | 2.4 sampai 2.6 |
| Tahap 4   | Normalisasi min-max dan penentuan ambang τ dari data tuning                                                                                                                                                | 2.7            |
| Tahap 5   | Pengujian: IoU Kaggle, gagal selaras (Tabel 4), kinerja (Tabel 5, Gambar 3), uji hipotesis bootstrap (Tabel 6), AUC per fitur dan per sumber (Tabel 7), contoh benar dan salah (Gambar 5), waktu komputasi | 2.8 dan Bab 3  |
| Ringkasan | Grafik perbandingan metrik dan ringkasan angka utama                                                                                                                                                       |                |

## Masalah yang Mungkin Akan Terjadi

- **`FileNotFoundError` atau tidak ada citra terbaca.** Folder `Dataset` belum berada di folder kerja atau satu tingkat di atasnya, atau zip terekstrak menjadi `Dataset/Dataset/...`. Periksa lokasi yang dicetak sel pertama.
- **Angka berbeda dengan artikel setelah dataset diubah.** Hapus folder `hasil_notebook_artikel` atau set `HITUNG_ULANG = True`, karena hasil lama di CSV akan dipakai ulang.
- **`ModuleNotFoundError: No module named 'cv2'`.** Pasang `opencv-python` di environment yang sama dengan kernel Jupyter yang dipakai.
