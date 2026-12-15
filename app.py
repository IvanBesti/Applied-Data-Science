from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"

sns.set_theme(style="whitegrid")
st.set_page_config(
    page_title="Jaya Jaya Institut - Prediksi Dropout",
    page_icon="graduation_cap",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main {background-color: #F7F9FC;}
    .metric-card {
        background: white; border-radius: 14px; padding: 18px;
        border: 1px solid #E6EAF0; box-shadow: 0 2px 8px rgba(20, 40, 80, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()

st.title("Dashboard Risiko Dropout")
st.caption("Jaya Jaya Institut - Deteksi dini siswa berisiko berhenti kuliah")

tab_dashboard, tab_prediction = st.tabs(["Business Dashboard", "Prediksi Siswa"])

with tab_dashboard:
    total_students = len(df)
    dropout_count = int((df["Status"] == "Dropout").sum())
    graduate_count = int((df["Status"] == "Graduate").sum())
    dropout_rate = dropout_count / total_students

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Siswa", f"{total_students:,}")
    col2.metric("Dropout", f"{dropout_count:,}")
    col3.metric("Graduate", f"{graduate_count:,}")
    col4.metric("Tingkat Dropout", f"{dropout_rate:.1%}")

    left, right = st.columns([1.4, 1])

    with left:
        st.subheader("Distribusi Status Siswa")
        status_counts = df["Status"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=status_counts.index, y=status_counts.values, hue=status_counts.index, legend=False, ax=ax)
        ax.set_xlabel("Status")
        ax.set_ylabel("Jumlah Siswa")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Ringkasan Akademik")
        summary = pd.DataFrame(
            {
                "Metrik": [
                    "Rata-rata usia",
                    "Rata-rata grade semester 1",
                    "Rata-rata grade semester 2",
                    "Siswa penerima beasiswa",
                ],
                "Nilai": [
                    f"{df['Age_at_enrollment'].mean():.1f} tahun",
                    f"{df['Curricular_units_1st_sem_grade'].mean():.1f}",
                    f"{df['Curricular_units_2nd_sem_grade'].mean():.1f}",
                    f"{df['Scholarship_holder'].mean():.1%}",
                ],
            }
        )
        st.dataframe(summary, hide_index=True, use_container_width=True)

    st.subheader("Dropout Berdasarkan Status Pembayaran Uang Kuliah")
    payment = (
        df.assign(Dropout=df["Status"].eq("Dropout"))
        .groupby("Tuition_fees_up_to_date")["Dropout"]
        .agg(["count", "mean"])
        .rename(index={0: "Belum Lunas", 1: "Lunas"})
        .reset_index()
    )
    payment.columns = ["Status Pembayaran", "Jumlah Siswa", "Persentase Dropout"]
    payment["Persentase Dropout"] = payment["Persentase Dropout"].map(lambda value: f"{value:.1%}")
    st.dataframe(payment, hide_index=True, use_container_width=True)

with tab_prediction:
    if not MODEL_PATH.exists():
        st.warning("Model belum diekspor. Jalankan seluruh cell notebook sampai tahap Evaluation.")
        st.stop()

    bundle = load_model()
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    defaults = bundle["defaults"]

    st.subheader("Masukkan Data Siswa")
    st.caption("Hanya fitur utama ditampilkan. Fitur lain diisi otomatis menggunakan nilai median atau modus dataset.")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Usia saat masuk", min_value=15, max_value=70, value=int(defaults["Age_at_enrollment"]))
        admission_grade = st.number_input("Nilai penerimaan", min_value=0.0, max_value=200.0, value=float(defaults["Admission_grade"]))
        tuition_paid = st.selectbox("Uang kuliah lunas", [1, 0], format_func=lambda value: "Ya" if value == 1 else "Tidak")
        debtor = st.selectbox("Memiliki tunggakan", [0, 1], format_func=lambda value: "Tidak" if value == 0 else "Ya")
    with col2:
        semester1_approved = st.number_input("SKS lulus semester 1", min_value=0, max_value=30, value=int(defaults["Curricular_units_1st_sem_approved"]))
        semester1_grade = st.number_input("Rata-rata nilai semester 1", min_value=0.0, max_value=20.0, value=float(defaults["Curricular_units_1st_sem_grade"]))
        semester1_enrolled = st.number_input("SKS diambil semester 1", min_value=0, max_value=30, value=int(defaults["Curricular_units_1st_sem_enrolled"]))
    with col3:
        semester2_approved = st.number_input("SKS lulus semester 2", min_value=0, max_value=30, value=int(defaults["Curricular_units_2nd_sem_approved"]))
        semester2_grade = st.number_input("Rata-rata nilai semester 2", min_value=0.0, max_value=20.0, value=float(defaults["Curricular_units_2nd_sem_grade"]))
        semester2_enrolled = st.number_input("SKS diambil semester 2", min_value=0, max_value=30, value=int(defaults["Curricular_units_2nd_sem_enrolled"]))

    col4, col5, col6 = st.columns(3)
    with col4:
        gender = st.selectbox("Gender", [0, 1], format_func=lambda value: "Female" if value == 0 else "Male")
    with col5:
        scholarship = st.selectbox("Penerima beasiswa", [0, 1], format_func=lambda value: "Tidak" if value == 0 else "Ya")
    with col6:
        displaced = st.selectbox("Mahasiswa merantau", [0, 1], format_func=lambda value: "Tidak" if value == 0 else "Ya")

    input_data = pd.DataFrame([defaults], columns=feature_columns)
    input_data.loc[0, "Age_at_enrollment"] = age
    input_data.loc[0, "Admission_grade"] = admission_grade
    input_data.loc[0, "Tuition_fees_up_to_date"] = tuition_paid
    input_data.loc[0, "Debtor"] = debtor
    input_data.loc[0, "Curricular_units_1st_sem_approved"] = semester1_approved
    input_data.loc[0, "Curricular_units_1st_sem_grade"] = semester1_grade
    input_data.loc[0, "Curricular_units_1st_sem_enrolled"] = semester1_enrolled
    input_data.loc[0, "Curricular_units_2nd_sem_approved"] = semester2_approved
    input_data.loc[0, "Curricular_units_2nd_sem_grade"] = semester2_grade
    input_data.loc[0, "Curricular_units_2nd_sem_enrolled"] = semester2_enrolled
    input_data.loc[0, "Gender"] = gender
    input_data.loc[0, "Scholarship_holder"] = scholarship
    input_data.loc[0, "Displaced"] = displaced

    probability = float(model.predict_proba(input_data)[0, 1])

    st.divider()
    result_col, factor_col = st.columns([1, 1])
    with result_col:
        st.subheader("Hasil Prediksi")
        if probability >= 0.6:
            st.error(f"Risiko tinggi: **{probability:.1%}**")
        elif probability >= 0.4:
            st.warning(f"Risiko sedang: **{probability:.1%}**")
        else:
            st.success(f"Risiko rendah: **{probability:.1%}**")
        st.progress(min(probability, 1.0))
        st.caption("Probabilitas menggambarkan risiko Dropout, bukan kepastian.")

    with factor_col:
        st.subheader("Faktor Paling Berpengaruh")
        importance = bundle.get("feature_importance", {})
        if importance:
            top = pd.Series(importance).sort_values(ascending=True).tail(10)
            fig, ax = plt.subplots(figsize=(7, 4))
            top.plot(kind="barh", ax=ax, color="#4C78A8")
            ax.set_xlabel("Importance")
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Simulasi Perubahan Kondisi")
    st.caption("Bandingkan probabilitas sebelum dan sesudah perubahan pembinaan atau administrasi.")
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        scenario_tuition = st.selectbox(
            "Skenario status pembayaran",
            [tuition_paid, 1],
            format_func=lambda value: "Lunas" if value == 1 else "Belum Lunas",
            key="scenario_tuition",
        )
    with sim_col2:
        scenario_approved = st.slider(
            "Tambahan SKS lulus semester 2",
            min_value=0,
            max_value=10,
            value=1,
        )

    scenario_data = input_data.copy()
    scenario_data.loc[0, "Tuition_fees_up_to_date"] = scenario_tuition
    scenario_data.loc[0, "Curricular_units_2nd_sem_approved"] = (
        semester2_approved + scenario_approved
    )
    scenario_probability = float(model.predict_proba(scenario_data)[0, 1])
    change = scenario_probability - probability

    sim1, sim2, sim3 = st.columns(3)
    sim1.metric("Probabilitas Awal", f"{probability:.1%}")
    sim2.metric("Probabilitas Skenario", f"{scenario_probability:.1%}")
    sim3.metric("Perubahan Risiko", f"{change:+.1%}")
