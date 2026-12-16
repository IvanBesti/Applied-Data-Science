# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut merupakan salah satu institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan memiliki reputasi baik dalam mencetak lulusan. Namun, angka siswa yang tidak menyelesaikan pendidikan (*dropout*) masih tinggi dan berpotensi mengganggu keberlanjutan akademik maupun operasional institusi. Untuk membantu tim akademik mengambil tindakan preventif sebelum siswa benar-benar berhenti kuliah, diperlukan pemetaan faktor risiko melalui dashboard bisnis dan sistem prediksi berbasis machine learning.

### Permasalahan Bisnis

1. Seberapa besar proporsi siswa yang mengalami *dropout* dibandingkan siswa yang lulus (*graduate*) dan masih aktif (*enrolled*) di Jaya Jaya Institut?
2. Faktor akademik, finansial, demografi, dan program studi apa saja yang paling berkaitan dengan tingginya risiko *dropout*?
3. Bagaimana institusi dapat memonitor performa siswa dan kondisi *dropout* secara berkala?
4. Bagaimana institusi dapat mengidentifikasi siswa aktif (*enrolled*) yang berisiko *dropout* sedini mungkin agar dapat memprioritaskan intervensi dan bimbingan khusus?

### Cakupan Proyek

- **Tahapan Pengerjaan:** *Business Understanding*, *Data Understanding* (inspeksi kualitas data, dokumentasi arti kode kategori, EDA berpasangan, dan uji statistik *chi-square* / korelasi Pearson), *Business Dashboard* (visualisasi KPI dan faktor risiko pada Google Looker Studio), *Data Preparation* (pembuatan dataset dashboard berlabel ramah pembaca, pembingkaian target biner `Dropout` vs `Graduate`, pemisahan siswa `Enrolled`, dan penyusunan `Pipeline` preprocessing tanpa *data leakage*), *Modeling* (`StratifiedKFold` 5-fold + `GridSearchCV` pada 3 kandidat model), *Evaluation* (perbandingan *train* vs *test*, *threshold analysis* OOF, *permutation importance*, audit *fairness* gender, simulasi kebijakan, dan penilaian risiko siswa `Enrolled`), serta *Deployment* prototype interaktif.
- **Tools yang Digunakan:** Python (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `joblib`), Google Looker Studio untuk *business dashboard*, serta Streamlit dan Streamlit Community Cloud untuk prototype aplikasi prediksi.
- **Deliverable Proyek:** `notebook.ipynb`, `dashboard_ready_student_performance.csv`, `model/dropout_pipeline.joblib`, `app.py`, `README.md`, `requirements.txt`, `ivan_jaelani_besti_dicoding-dashboard.png`, dan `ivan_jaelani_besti_dicoding-video.mp4`.
- **Batasan Proyek:**
  - Siswa berstatus `Enrolled` (`794` siswa) **tidak digunakan dalam pelatihan maupun pengujian model** karena status akhirnya belum diketahui, melainkan diprediksi secara terpisah sebagai daftar prioritas pendampingan.
  - Titik waktu penggunaan model berada pada **akhir tahun akademik pertama**, karena model menggunakan profil pendaftaran/administrasi bersama jumlah SKS dan rata-rata nilai Semester 1 dan Semester 2.

### Persiapan

- **Sumber Data:** [Jaya Jaya Institut Students' Performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance) (berkas lokal: `data.csv`, 4.424 baris dan 37 kolom dengan pemisah `;`).
- **Setup Environment (disarankan Python 3.11 / 3.12):**

```bash
cd a590_proyek_akhir
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Menjalankan Notebook:**

```bash
pip install notebook
jupyter notebook notebook.ipynb
```

Jalankan seluruh cell secara berurutan (*Restart & Run All*). Proses ini akan menghasilkan `dashboard_ready_student_performance.csv` serta mengekspor pipeline terlatih lengkap ke `model/dropout_pipeline.joblib`.

## Business Dashboard

Dashboard **Student Retention Monitoring** di Google Looker Studio disusun dari `dashboard_ready_student_performance.csv` untuk membantu pihak manajemen dan kemahasiswaan memantau kondisi akademik serta faktor risiko *dropout* secara berkala.

- **Tautan Dashboard:** [Looker Studio - Dashboard Jaya Jaya Institut](https://datastudio.google.com/reporting/5462f82b-138f-431e-b9f6-0db349c9d0ff)

Komponen utama yang dimonitor pada dashboard meliputi:

1. **KPI Ringkasan Populasi:** Total **4.424 siswa** dengan proporsi **Dropout 32,12% (1.421 siswa)**, **Graduate 49,93% (2.209 siswa)**, dan **Enrolled 17,95% (794 siswa)**.
2. **Performa Akademik Semester 1 dan Semester 2 per Status:** Rata-rata mata kuliah lulus dan nilai rata-rata menunjukkan kesenjangan tajam — `Graduate` lulus **6,23** (Sem 1, nilai **12,64**) dan **6,18** (Sem 2, nilai **12,70**); `Enrolled` lulus **4,32** (Sem 1, nilai **11,13**) dan **4,06** (Sem 2, nilai **11,12**); sedangkan `Dropout` hanya lulus **2,55** (Sem 1, nilai **7,26**) dan turun ke **1,94** (Sem 2, nilai **5,90**).
3. **Proporsi Dropout per Faktor Finansial & Demografi:**
   - Status pembayaran UKT (`Tuition_Status`): **Belum Lunas 86,55%** *dropout* vs **Lunas 24,74%**.
   - Kepemilikan tunggakan (`Debtor_Label`): **Memiliki Tunggakan 62,03%** *dropout* vs **Tidak 28,28%**.
   - Penerima beasiswa (`Scholarship_Label`): **Bukan Penerima 38,71%** *dropout* vs **Penerima Beasiswa 12,19%** (tingkat lulus **75,98%**).
   - Kelompok usia terurut (`Age_Group`): **`<=20 tahun` 21,25%**, **`21–25 tahun` 35,63%**, **`26–30 tahun` 59,79%**, dan **`>30 tahun` 53,63%**.
   - Gender (`Gender_Label`): **`Male` 45,05%** *dropout* vs **`Female` 25,10%**.
4. **Dropout Rate & Jumlah Mahasiswa (`n`) per Program Studi:** Menampilkan persentase *dropout* sekaligus ukuran populasi tiap prodi agar program studi berisiko tinggi dengan `n` besar (*Management (evening)* 50,75% dari `n=268`, *Informatics Engineering* 54,12% dari `n=170`, *Equinculture* 55,32% dari `n=141`) dapat dibedakan dari prodi berpopulasi sangat kecil (*Biofuel Production Technologies* 66,67% dari `n=12`).
5. **Filter Interaktif:** Filter berdasarkan **Program Studi**, **Gender**, **Waktu Kuliah** (*Daytime*/*Evening*), dan **Beasiswa**.

![Dashboard](ivan_jaelani_besti_dicoding-dashboard.png)

## Model Machine Learning

**Model terpilih:** `LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)` di dalam satu `Pipeline` (`ColumnTransformer` dengan `OneHotEncoder(handle_unknown="ignore")` untuk fitur kategorikal `Course`, `SimpleImputer` untuk fitur biner/numerik, dan `StandardScaler` untuk 7 fitur numerik). Model dilatih **hanya** pada **3.630 siswa** berstatus final (`Dropout` = 1, `Graduate` = 0) dengan pembagian *stratified* 80:20 (`2.904` latih / `726` uji) dan disetel menggunakan `GridSearchCV` + `StratifiedKFold(n_splits=5)` pada data latih saja dengan metrik utama `average_precision` (**PR-AUC**).

**Perbandingan Kandidat Model (5-Fold CV Data Latih):**

| Model | CV PR-AUC | CV ROC-AUC | CV F1 | CV Recall | CV Precision |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0,9465** | 0,9482 | **0,8786** | **0,8628** | 0,8951 |
| Random Forest | 0,9461 | **0,9502** | 0,8673 | 0,8338 | 0,9037 |
| Gradient Boosting | 0,9452 | 0,9474 | 0,8711 | 0,8329 | **0,9137** |

`Logistic Regression` dipilih karena meraih **CV PR-AUC**, **CV F1**, dan **CV Recall** tertinggi sekaligus transparan ketika menjelaskan alasan risiko kepada tim akademik dan siswa. Berkas pipeline tersimpan pada `model/dropout_pipeline.joblib`.

**Hasil Evaluasi pada Data Uji Asli (`726` siswa, tanpa resampling):**

| Metrik (Kelas Dropout) | Ambang Operasional `0,40` | Ambang Standar `0,50` |
|---|---:|---:|
| Recall | **0,9507** | 0,9296 |
| Precision | 0,8133 | **0,8684** |
| F1-Score | 0,8766 | **0,8980** |
| ROC-AUC | **0,9762** | **0,9762** |
| PR-AUC | **0,9740** | **0,9740** |

- **Interpretasi Bisnis & Pemilihan Ambang:** Pemilihan ambang didasarkan pada evaluasi *out-of-fold* (OOF) data latih: ambang operasional `0,40` dipilih untuk penyaringan awal karena meraih **OOF Recall `0,8848`** (**OOF Precision `0,8433`**), sedangkan ambang batas atas **`0,60`** dipakai untuk menandai **Risiko Tinggi** karena mencapai **OOF Precision `0,9215`** (**OOF Recall `0,8259`**). Pada data uji asli (`284` siswa *dropout*, `442` *graduate*), ambang `0,40` menangkap **270 dari 284 siswa *dropout*** (*False Negative* hanya `14` siswa), sementara `62` siswa yang lulus ikut tertandai (*False Positive*) untuk menerima pendampingan preventif berbiaya rendah. Skor probabilitas dipakai sebagai daftar prioritas bimbingan (`<0,40` Risiko Rendah, `0,40–0,59` Risiko Sedang, `>=0,60` Risiko Tinggi), bukan keputusan otomatis. Perlu dicatat bahwa nilai evaluasi pada *test set* (`ROC-AUC 0,9762`, `PR-AUC 0,9740`) sedikit lebih tinggi daripada hasil validasi silang (`CV ROC-AUC 0,9482`, `CV PR-AUC 0,9465`); angka validasi silang dipandang sebagai estimasi generalisasi yang lebih konservatif.
- **Faktor Paling Berpengaruh (*Permutation Importance* PR-AUC pada Pipeline):** `Curricular_units_2nd_sem_approved` (`0,2857`), `Curricular_units_1st_sem_approved` (`0,0916`), `Curricular_units_2nd_sem_enrolled` (`0,0535`), `Curricular_units_1st_sem_enrolled` (`0,0388`), `Tuition_fees_up_to_date` (`0,0174`), `Curricular_units_2nd_sem_grade` (`0,0133`), dan `Course` (`0,0094`).
- **Prediksi Masa Depan pada `794` Siswa `Enrolled`:** Model memetakan **375 siswa (47,23%)** ke **Risiko Tinggi (`>=0,60`)**, **146 siswa (18,39%)** ke **Risiko Sedang (`0,40–0,59`)**, dan **273 siswa (34,38%)** ke **Risiko Rendah (`<0,40`)**.
- **Audit Fairness & Batasan Model:** `Gender` tidak dimasukkan sebagai fitur model; pada data uji (ambang `0,40`), *Recall* kelas *Dropout* tetap tinggi baik pada `Female` (`0,9385`) maupun `Male` (`0,9610`), sementara *Positive Prediction Rate* lebih tinggi pada `Male` (`0,6076` vs `0,3584`) seiring *base rate* aktual *dropout* `Male` yang lebih tinggi (`0,5347` vs `0,2968` pada data uji). *Precision* pada `Female` (`0,7771`) lebih rendah daripada `Male` (`0,8457`) dengan *False Positive Rate* `0,1136` pada `Female` dan `0,2015` pada `Male`, sehingga intervensi wajib bersifat suportif tanpa stigma. Keterbatasan model meliputi ukuran data uji (`726` siswa), ketergantungan pada performa Semester 1 dan Semester 2 (sehingga prediksi dilakukan di akhir tahun pertama), serta status akhir siswa `Enrolled` yang belum final sehingga akurasi prediksi jangka panjang perlu dievaluasi ulang setiap akhir tahun akademik.

## Menjalankan Sistem Machine Learning

Prototype web Streamlit dapat diakses secara daring melalui Streamlit Community Cloud (dideploy dengan **Python 3.12** agar sesuai dengan versi paket pada `requirements.txt`):

- **Tautan Prototype:** [Streamlit - Prediksi Risiko Dropout Siswa](https://applied-data-science-kjccw8g7fql7rq678sqfoe.streamlit.app/)

Untuk menjalankan secara lokal dari folder submission:

```bash
cd a590_proyek_akhir
python3 -m streamlit run app.py
```

Alur penggunaan prototype:
1. Isi **Profil Siswa** (`Program studi`, `Usia saat masuk`, `Penerima beasiswa`, `Uang kuliah lunas`, dan `Memiliki tunggakan`) — ke-11 fitur form identik dengan `MODEL_FEATURES` pada `model/dropout_pipeline.joblib`.
2. Isi **Performa Akademik** Semester 1 dan Semester 2 (`Jumlah SKS diambil`, `Jumlah SKS lulus`, `Rata-rata nilai`).
3. Pilih **Skenario status pembayaran** (`Tetap pada kondisi awal` atau `Asumsikan lunas`) untuk menyimulasikan dampak intervensi finansial, lalu tekan **Analisis Risiko Siswa**.

## Conclusion

1. **Tingkat Dropout di Jaya Jaya Institut:** Dari **4.424 siswa**, sebanyak **32,12% (1.421 siswa)** mengalami *dropout*, **49,93% (2.209 siswa)** berhasil *graduate*, dan **17,95% (794 siswa)** masih berstatus *enrolled*.
2. **Faktor Utama yang Berkaitan dengan Risiko Dropout:**
   - **Kondisi Finansial:** Siswa dengan UKT belum lunas mencatat *dropout rate* **86,55%** vs **24,74%** pada yang lunas; siswa bertunggakan mencatat **62,03%** vs **28,28%**; dan bukan penerima beasiswa mencatat **38,71%** vs **12,19%** pada penerima beasiswa (`Graduate` **75,98%**).
   - **Performa Akademik Semester 1–2:** Siswa `Dropout` rata-rata hanya lulus **2,55 mata kuliah** di Semester 1 (nilai **7,26**) dan turun ke **1,94** di Semester 2 (nilai **5,90**), jauh di bawah `Graduate` (**6,23** / nilai **12,64** dan **6,18** / nilai **12,70**), dengan korelasi terkuat pada kelulusan Semester 2 ($r = -0,6540$) dan nilai Semester 2 ($r = -0,6054$).
   - **Program Studi & Demografi:** *Dropout rate* tertinggi muncul pada *Biofuel Production Technologies* (**66,67%**, `n=12`), *Equinculture* (**55,32%**, `n=141`), *Informatics Engineering* (**54,12%**, `n=170`), dan *Management (evening)* (**50,75%**, `n=268`) dibandingkan *Nursing* (**15,40%**, `n=766`); kelompok usia **26–30 tahun (59,79%)** dan **`>30 tahun` (53,63%)** jauh lebih tinggi daripada `<=20 tahun` (**21,25%**); siswa `Male` (**45,05%**) lebih tinggi daripada `Female` (**25,10%**); serta kelas malam (**42,86%**) lebih tinggi daripada kelas siang (**30,80%**).
3. **Monitoring Berkala melalui Dashboard:** Dashboard Looker Studio menyatukan KPI status siswa, perbandingan kelulusan dan nilai Semester 1–2, perbandingan faktor finansial, kelompok usia, gender, serta grafik prodi lengkap dengan jumlah populasi (`n`) dan 4 filter interaktif. Karena data saat ini bersifat *snapshot* satu periode, dataset dashboard perlu diperbarui (*refresh*) setiap akhir semester agar pemantauan berkala antar periode dapat berjalan.
4. **Identifikasi Dini Siswa Aktif (`Enrolled`):** Model `Logistic Regression` dalam `Pipeline` mencapai **Test PR-AUC 0,9740**, **Test ROC-AUC 0,9762** (estimasi CV lebih konservatif: **CV PR-AUC 0,9465**, **CV ROC-AUC 0,9482**), dan **Recall 0,9507** pada ambang operasional `0,40`. Ketika diterapkan pada **794 siswa `Enrolled`**, model menyaring **375 siswa (47,23%)** berisiko tinggi dan **146 siswa (18,39%)** berisiko sedang sebagai daftar prioritas bimbingan pada prototype Streamlit.
5. **Ringkasan Profil Siswa Berisiko Tertinggi:** Secara keseluruhan, profil dengan kecenderungan *dropout* tertinggi adalah siswa yang belum melunasi UKT atau memiliki tunggakan, tidak menerima beasiswa, berusia 26 tahun ke atas (terutama 26–30 tahun atau kelas malam), serta hanya meluluskan sedikit mata kuliah dengan nilai rendah pada Semester 1 dan Semester 2.

## Rekomendasi Action Items

1. **[Temuan: Siswa dengan UKT belum lunas memiliki *dropout rate* 86,55% dan siswa bertunggakan 62,03%; pada simulasi data uji (`n=103` siswa UKT belum lunas), perubahan status menjadi lunas menurunkan rata-rata probabilitas prediksi *dropout* model dari 93,73% menjadi 82,68% (bukan bukti hubungan sebab-akibat)]**
   - **Sasaran:** Seluruh siswa dengan status `Tuition_fees_up_to_date = 0` atau `Debtor = 1` sejak awal semester.
   - **Intervensi & Pelaksana:** Bagian Keuangan dan Kemahasiswaan menghubungi siswa sebelum tenggat KRS untuk menawarkan skema cicilan bertahap, penundaan jatuh tempo terstruktur, atau prioritas beasiswa darurat.
   - **Indikator Keberhasilan:** Target usulan awal berupa penurunan proporsi *dropout* kelompok siswa belum lunas/bertunggakan sebesar 10 poin persentase pada evaluasi tahun akademik berikutnya (dikalibrasi bersama manajemen) dan peningkatan tingkat pelunasan UKT sebelum ujian akhir semester.
2. **[Temuan: Penurunan kelulusan mata kuliah Semester 1–2 ($r = -0,6540$) membedakan siswa `Dropout` (rata-rata lulus 2,55 dan 1,94 MK) dari `Graduate` (6,23 dan 6,18 MK), serta model menyaring 375 siswa `Enrolled` berisiko tinggi (`>=0,60`)]**
   - **Sasaran:** 375 siswa `Enrolled` pada kategori Risiko Tinggi (`>=0,60`) dan 146 siswa Risiko Sedang (`0,40–0,59`), terutama yang lulus `<4` mata kuliah atau memiliki rata-rata nilai `<10` pada Semester 1–2.
   - **Intervensi & Pelaksana:** Dosen Wali / Penasihat Akademik dan Unit Bimbingan Konseling menjadwalkan sesi konsultasi akademik wajib pada minggu ke-2 semester berjalan, pembatasan beban SKS adaptif, serta kelas *tutoring* mata kuliah inti menggunakan daftar skor dari prototype Streamlit.
   - **Indikator Keberhasilan:** Target usulan awal berupa kenaikan rata-rata rasio kelulusan mata kuliah (*Approval Rate*) kelompok sasaran sebesar 15% dan penurunan laju *dropout* kelompok `Enrolled` berisiko tinggi setiap akhir semester.
3. **[Temuan: Program studi dengan populasi `n > 100` yang memiliki *dropout rate* tertinggi adalah *Equinculture* (55,32%, `n=141`, 78 dropout), *Informatics Engineering* (54,12%, `n=170`, 92 dropout), dan *Management (evening)* (50,75%, `n=268`, 136 dropout)]**
   - **Sasaran:** Mahasiswa tahun pertama pada program studi dengan *dropout rate* `>50%` dan populasi `n > 100`.
   - **Intervensi & Pelaksana:** Ketua Program Studi bersama Tim Kurikulum melakukan audit mata kuliah dengan tingkat ketidaklulusan tertinggi di Semester 1–2, menyediakan *bridging class* untuk mahasiswa baru, dan membuka klinik praktikum/tugas mingguan.
   - **Indikator Keberhasilan:** Target usulan awal berupa penurunan *dropout rate* ketiga program studi sasaran ke bawah 40% dalam dua periode akademik berturut-turut.
4. **[Temuan: Kelompok usia 26–30 tahun (59,79%) dan `>30 tahun` (53,63%), jalur masuk *Over 23 years old* (55,41%, `n=785`), serta mahasiswa kelas malam (42,86%) memiliki *dropout rate* jauh lebih tinggi daripada mahasiswa reguler `<=20 tahun` (21,25%)]**
   - **Sasaran:** Mahasiswa dewasa (`>=26 tahun`) dan mahasiswa kelas malam (`Evening`).
   - **Intervensi & Pelaksana:** Bagian Akademik dan Layanan Mahasiswa menyediakan opsi konsultasi dosen wali di luar jam kerja (sesi malam/daring), rekaman materi asinkron, serta modul pembelajaran fleksibel agar mahasiswa pekerja tetap dapat menyelesaikan evaluasi semester.
   - **Indikator Keberhasilan:** Target usulan awal berupa peningkatan tingkat keikutsertaan evaluasi akhir semester dan penurunan *dropout rate* mahasiswa usia `>=26 tahun` serta kelas malam sebesar 8 poin persentase per tahun akademik.
