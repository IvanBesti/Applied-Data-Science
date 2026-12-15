# Proyek Akhir: Prediksi Student Dropout

## Business Understanding

Jaya Jaya Institut adalah institusi pendidikan yang telah berdiri sejak tahun 2000 dan banyak menghasilkan lulusan dengan reputasi baik. Namun, jumlah siswa yang tidak menyelesaikan pendidikan atau dropout tetap menjadi risiko operasional dan kualitas layanan institusi.

Tujuan proyek ini adalah mendeteksi siswa berisiko dropout sedini mungkin agar tim akademik dapat memberikan bimbingan dan intervensi khusus.

### Permasalahan Bisnis

1. Tim akademik belum memiliki sistem dini untuk memprioritaskan siswa berisiko.
2. Fakta akademik, pembayaran, dan karakteristik siswa perlu diringkas menjadi satu indikator risiko.
3. Pemilihan model perlu mempertimbangkan recall dan biaya kegagalan mendeteksi siswa dropout, bukan hanya akurasi.
4. Prediksi perlu disajikan melalui dashboard yang mudah digunakan.

### Cakupan Proyek

- Memahami dan membersihkan dataset Students' Performance.
- Melakukan analisis data dan visualisasi status akademik.
- Membuat target biner: `Dropout` sebagai 1 dan `Graduate`/`Enrolled` sebagai 0.
- Membandingkan Logistic Regression dan Random Forest.
- Mengevaluasi precision, recall, F1-score, ROC-AUC, dan confusion matrix.
- Memeriksa fitur berpengaruh, bias berdasarkan gender, dan simulasi perubahan kondisi.
- Mengekspor pipeline/model ke format `.joblib`.
- Membuat dashboard dan prototipe prediksi menggunakan Streamlit.

## Sumber Data

Dataset berasal dari [Dicoding Dataset - Students Performance](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md).

File lokal yang digunakan:

- `data.csv`: dataset 4.424 baris dan 37 kolom.
- `dashboard_ready_student_performance.csv`: dataset hasil olah yang siap diunggah ke Looker Studio, satu baris per siswa dengan label dan metrik dashboard.
- `notebook.ipynb`: seluruh proses data science dari persiapan sampai evaluasi.
- `app.py`: prototype prediksi Streamlit.
- `model/dropout_model.joblib`: model scikit-learn hasil pelatihan.
- `model/dropout_model.json`: parameter model portabel untuk deployment Streamlit Community Cloud.
- `Ivan-Jaelani-Besti_dicoding-dashboard.png`: screenshot dashboard Looker Studio.
- `Ivan-Jaelani-Besti_dicoding-video.mp4`: video penjelasan dashboard, machine learning, dan conclusion.
- `requirements.txt`: dependency lengkap untuk menjalankan seluruh notebook dan prototype Streamlit.
- `runtime.txt`: versi runtime Python untuk deployment.

## Setup Environment

```bash
cd a590_proyek_akhir
python -m pip install -r requirements.txt
```

## Menjalankan Notebook

```bash
jupyter notebook notebook.ipynb
```

Gunakan kernel Python 3, lalu jalankan seluruh cell secara berurutan. Evaluation akan mengekspor model ke `model/dropout_model.joblib`.

## Menjalankan Dashboard

```bash
cd a590_proyek_akhir
python3 -m streamlit run app.py
```

Gunakan perintah `python3 -m streamlit` jika terminal menampilkan `command not found: streamlit`. Bentuk ini memastikan Streamlit dijalankan dari environment Python tempat paket dipasang.

Jika paket belum tersedia, pasang terlebih dahulu:

```bash
python3 -m pip install -r requirements.txt
```

`requirements.txt` mencakup dependency untuk menjalankan prototype dan seluruh proses notebook, termasuk Streamlit, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn, Joblib, serta Jupyter/Notebook. Prototype di Streamlit Community Cloud menggunakan artifact `model/dropout_model.json`, sehingga tidak memuat atau meng-unpickle model `.joblib` yang rentan terhadap perbedaan versi library.

## Business Dashboard

Dashboard Looker Studio untuk memantau distribusi status siswa, performa akademik, dan faktor administrasi dapat diakses melalui:

**[Looker Studio - Dashboard Jaya Jaya Institut](https://datastudio.google.com/reporting/5462f82b-138f-431e-b9f6-0db349c9d0ff)**

Screenshot dashboard tersedia pada:

- `Ivan-Jaelani-Besti_dicoding-dashboard.png`

Dashboard wajib ditinjau oleh pengguna dengan akses publik/viewer. Visualisasi mencakup distribusi status siswa, performa akademik, status pembayaran, beasiswa, tunggakan, dan kelompok risiko. Angka pada dashboard merupakan pola historis dataset dan bukan kepastian penyebab dropout.

## Prototype Machine Learning

Prototype yang sudah dideploy dapat diakses melalui:

**[Streamlit - Prediksi Risiko Dropout Siswa](https://applied-data-science-kvtwfzka7ehhabcx5u57af.streamlit.app/)**

Prototype Streamlit berfokus pada satu alur penggunaan:

1. Pengguna memasukkan profil dan kondisi administrasi siswa.
2. Pengguna mengisi performa akademik semester 1 dan semester 2.
3. Pengguna menekan **Analisis Risiko Siswa**.
4. Prototype menampilkan level risiko, probabilitas dropout, ringkasan kondisi, dan faktor paling berpengaruh.

Deploy aplikasi ini ke Streamlit Community Cloud dengan `app.py` sebagai entry point dan `requirements.txt` sebagai dependency file.

## Conclusion

Proyek ini membangun mekanisme deteksi dini yang tidak hanya berorientasi pada angka akurasi, tetapi juga pada kemampuan model mengenali siswa berisiko dropout. Logistic Regression dipilih sebagai model terbaik dan menghasilkan akurasi sekitar 87%, recall dropout 83%, serta F1-score dropout 81%. Dengan hasil tersebut, model dapat membantu Jaya Jaya Institut memprioritaskan pendampingan, meskipun tetap memerlukan verifikasi lanjutan oleh tim akademik.

### Gambaran Pola dari Data Siswa

**Siswa dengan kecenderungan untuk menyelesaikan studi menunjukkan jejak performa yang relatif kuat.** Berdasarkan data, siswa Graduate rata-rata lulus sekitar 6 mata kuliah pada semester 1 maupun semester 2. Rata-rata nilai mereka juga berada pada kisaran 12,64 pada semester 1 dan 12,70 pada semester 2. Kelancaran administrasi tampak sejalan dengan pencapaian tersebut: sekitar 56% siswa yang memiliki status pembayaran lunas tercatat sebagai Graduate.

**Dukungan finansial juga tampak sebagai pembeda yang perlu diperhatikan.** Sekitar 76% penerima beasiswa berhasil mencapai status Graduate. Temuan ini tidak berarti beasiswa secara langsung menentukan kelulusan, tetapi mengindikasikan bahwa dukungan biaya dan dukungan belajar dapat membantu siswa mempertahankan kesinambungan pendidikan.

**Di sisi lain, siswa yang berstatus Dropout memperlihatkan penurunan yang lebih mencolok pada sisi akademik dan administrasi.** Rata-rata mereka hanya lulus sekitar 2,55 mata kuliah pada semester 1 dan 1,94 mata kuliah pada semester 2. Rata-rata nilai semester 1 dan semester 2 masing-masing sekitar 7,26 dan 5,90, jauh di bawah kelompok Graduate. Pola ini menjadi sinyal penting bagi institusi untuk melakukan evaluasi akademik lebih awal.

Kondisi pembayaran memperkuat sinyal tersebut. Sebanyak sekitar 86,6% siswa yang belum melunasi uang kuliah tercatat sebagai Dropout, sedangkan sekitar 62% siswa yang memiliki tunggakan juga berada pada status Dropout. Hambatan finansial dapat membatasi konsentrasi belajar, akses terhadap layanan akademik, atau kelangsungan proses studi.

Rata-rata usia siswa Dropout saat enrollment juga lebih tinggi, yaitu sekitar 26 tahun dibandingkan sekitar 21,78 tahun pada siswa Graduate dan 22,37 tahun pada siswa Enrolled. Usia yang lebih tinggi dapat beriringan dengan tanggung jawab kerja atau keluarga, meskipun hal ini bukan penyebab tunggal dan perlu ditafsirkan bersama faktor individu lainnya.

**Siswa Enrolled menunjukkan posisi yang perlu dipantau secara khusus.** Kelompok ini masih memiliki aktivitas akademik yang relatif stabil, dengan rata-rata nilai sekitar 11,13 pada semester 1 dan 11,12 pada semester 2 serta sekitar 4 mata kuliah lulus di setiap semester. Namun, performanya belum setinggi kelompok Graduate dan berpotensi menurun jika masalah akademik atau administrasi tidak ditangani.

Secara keseluruhan, data ini menggambarkan bahwa risiko dropout tidak ditentukan oleh satu faktor saja, melainkan hasil kombinasi performa akademik, kelancaran pembayaran, dukungan beasiswa, serta kondisi personal siswa. Karena model belum dapat membuktikan hubungan sebab-akibat, hasilnya sebaiknya digunakan sebagai pemicu intervensi yang kemudian divalidasi melalui komunikasi langsung, pembinaan dosen, dan proses administrasi institusi.

## Rekomendasi Action Items

1. Buat daftar prioritas intervensi mingguan untuk siswa dengan probabilitas dropout tinggi.
2. Memonitor pembayaran uang kuliah, tunggakan, dan keberhasilan mata kuliah semester 1-2 secara berkala.
3. Hubungi siswa berisiko untuk konseling akademik, keuangan, dan rencana studi.
4. Lakukan audit bias per gender dan kelompok siswa sebelum penggunaan skala operasional.
5. Latih ulang model setiap periode akademik menggunakan data terbaru.
6. Validasi recall model pada data baru untuk memastikan deteksi siswa dropout tetap andal.
