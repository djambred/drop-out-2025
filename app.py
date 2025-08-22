
import os
import io
import json
import time
import base64
import pickle
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

APP_TITLE = "EduTrackAI — Dropout Prediction & Advisor"
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

DEFAULT_FEATURES = [
    "gpa","attendance_rate","lms_logins_last_30d","assignments_missed",
    "economic_stress","peer_engagement","stress_level"
]

# ----------------------
# Utilities
# ----------------------
def save_model(model, feature_cols):
    with open(os.path.join(ARTIFACT_DIR, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(ARTIFACT_DIR, "feature_cols.json"), "w") as f:
        json.dump(feature_cols, f)

def load_model():
    try:
        with open(os.path.join(ARTIFACT_DIR, "model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(ARTIFACT_DIR, "feature_cols.json"), "r") as f:
            feature_cols = json.load(f)
        return model, feature_cols
    except Exception:
        return None, None

def to_excel_bytes(df: pd.DataFrame, sheet_name="Sheet1"):
    import io
    from pandas import ExcelWriter
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return output.getvalue()

def kpi(label, value, help_text=None):
    st.metric(label, value, help=help_text)

def risk_bucket(prob):
    if prob >= 0.66:
        return "High"
    if prob >= 0.33:
        return "Moderate"
    return "Low"

def advisor_rules(row):
    tips = []
    if row.get("pred_prob", 0) >= 0.66:
        tips.append("Segera jadwalkan konsultasi akademik 1-on-1.")
    if row.get("gpa", 3.0) < 2.5:
        tips.append("Rujuk ke program bimbingan belajar atau remedial.")
    if row.get("attendance_rate", 1.0) < 0.75:
        tips.append("Hubungi dosen wali untuk rencana perbaikan kehadiran.")
    if row.get("assignments_missed", 0) > 3:
        tips.append("Buatkan rencana penyelesaian tugas tertunggak.")
    if row.get("economic_stress", 0) >= 2:
        tips.append("Informasikan beasiswa/relaksasi UKT/bantuan finansial.")
    if row.get("peer_engagement", 1.0) < 0.4:
        tips.append("Dorong ikut komunitas/bimbingan sebaya.")
    if row.get("stress_level", 0) > 0.7:
        tips.append("Sarankan konseling psikolog kampus.")
    if row.get("sentiment_score", 0) < -0.2:
        tips.append("Tindak lanjuti keluhan/feedback negatif secara personal.")
    if not tips:
        tips.append("Pertahankan dan berikan penguatan positif.")
    return tips

# ----------------------
# Sidebar
# ----------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.sidebar.title("Navigasi")
page = st.sidebar.radio("Pilih halaman:", ["Dashboard","Train & Evaluate","Predict","NLP Sentiment","Advisor Bot","Admin"])
st.sidebar.info("Gunakan sampel: students_sample.csv")

# ----------------------
# Data upload / state
# ----------------------
if "data" not in st.session_state:
    st.session_state["data"] = None

uploaded = st.sidebar.file_uploader("Upload CSV data", type=["csv"])
if uploaded:
    try:
        data = pd.read_csv(uploaded)
        st.session_state["data"] = data
        st.sidebar.success(f"Data dimuat: {data.shape[0]} baris, {data.shape[1]} kolom.")
    except Exception as e:
        st.sidebar.error(f"Gagal memuat CSV: {e}")

# ----------------------
# Pages
# ----------------------
st.title(APP_TITLE)

data = st.session_state.get("data")

if page == "Dashboard":
    st.subheader("Ikhtisar & KPI")
    if data is None:
        st.warning("Upload data untuk melihat dashboard. Atau gunakan students_sample.csv.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        with col1: kpi("Jumlah Mahasiswa", len(data))
        with col2:
            if "dropout_label" in data.columns:
                kpi("Rasio Dropout", f"{data['dropout_label'].mean():.1%}")
            else:
                kpi("Rasio Dropout", "—", "Kolom 'dropout_label' tidak ada")
        with col3:
            if "gpa" in data.columns:
                kpi("Rata-rata GPA", f"{data['gpa'].mean():.2f}")
            else:
                kpi("Rata-rata GPA", "—")
        with col4:
            if "attendance_rate" in data.columns:
                kpi("Rata-rata Kehadiran", f"{data['attendance_rate'].mean():.2f}")
            else:
                kpi("Rata-rata Kehadiran", "—")

        st.markdown("### Distribusi Risiko (jika sudah diprediksi)")
        if "pred_prob" in data.columns:
            buckets = data["pred_prob"].apply(risk_bucket).value_counts().reindex(["High","Moderate","Low"]).fillna(0)
            st.bar_chart(buckets)
        else:
            st.info("Belum ada kolom `pred_prob`. Latih model di halaman **Train & Evaluate** lalu lakukan prediksi di **Predict**.")

        st.markdown("### Contoh Data")
        st.dataframe(data.head(20))

elif page == "Train & Evaluate":
    st.subheader("Latih Model Klasifikasi")
    if data is None:
        st.warning("Upload data terlebih dahulu.")
    else:
        target_col = st.selectbox("Kolom target", options=[c for c in data.columns if data[c].dropna().isin([0,1]).all()] or ["dropout_label"])
        feature_cols = st.multiselect("Pilih fitur", options=[c for c in data.columns if c != target_col and pd.api.types.is_numeric_dtype(data[c])], default=[c for c in DEFAULT_FEATURES if c in data.columns])

        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        n_estimators = st.slider("RandomForest n_estimators", 50, 500, 200, 50)
        random_state = st.number_input("random_state", value=42, step=1)

        if st.button("Latih Model"):
            try:
                df_train = data.dropna(subset=feature_cols+[target_col])
                X = df_train[feature_cols].values
                y = df_train[target_col].values
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

                clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, class_weight="balanced")
                clf.fit(X_train, y_train)

                y_pred = clf.predict(X_test)
                y_prob = clf.predict_proba(X_test)[:,1]

                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, zero_division=0)
                rec = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                try:
                    auc = roc_auc_score(y_test, y_prob)
                except Exception:
                    auc = float("nan")

                save_model(clf, feature_cols)

                st.success("Model tersimpan ke artifacts/model.pkl")
                c1,c2,c3,c4,c5 = st.columns(5)
                c1.metric("Accuracy", f"{acc:.3f}")
                c2.metric("Precision", f"{prec:.3f}")
                c3.metric("Recall", f"{rec:.3f}")
                c4.metric("F1", f"{f1:.3f}")
                c5.metric("ROC-AUC", f"{auc:.3f}" if not np.isnan(auc) else "—")

                # Confusion Matrix
                cm = confusion_matrix(y_test, y_pred)
                st.markdown("#### Confusion Matrix")
                st.dataframe(pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"]))

                # ROC Curve
                try:
                    fpr, tpr, thr = roc_curve(y_test, y_prob)
                    fig = plt.figure()
                    plt.plot(fpr, tpr, label="ROC")
                    plt.plot([0,1],[0,1],"--")
                    plt.xlabel("FPR")
                    plt.ylabel("TPR")
                    plt.title("ROC Curve")
                    st.pyplot(fig)
                except Exception:
                    pass
            except Exception as e:
                st.error(f"Gagal melatih: {e}")

elif page == "Predict":
    st.subheader("Prediksi Risiko Dropout")
    model, feature_cols = load_model()
    if model is None:
        st.warning("Latih model terlebih dahulu di halaman **Train & Evaluate**.")
    else:
        st.info(f"Fitur yang dipakai model: {feature_cols}")
        if data is None:
            st.warning("Upload data untuk diprediksi.")
        else:
            df_pred = data.copy()
            missing = [c for c in feature_cols if c not in df_pred.columns]
            if missing:
                st.error(f"Kolom berikut tidak ada di data: {missing}")
            else:
                X = df_pred[feature_cols].fillna(df_pred[feature_cols].median()).values
                probs = model.predict_proba(X)[:,1]
                df_pred["pred_prob"] = probs
                df_pred["risk_bucket"] = df_pred["pred_prob"].apply(risk_bucket)

                st.success("Prediksi selesai.")
                st.dataframe(df_pred.head(30))

                # Download predicted results
                bytes_xlsx = to_excel_bytes(df_pred, sheet_name="Predictions")
                st.download_button("Download Hasil (Excel)", data=bytes_xlsx, file_name="predictions.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

                # Save to session
                st.session_state["data"] = df_pred


elif page == "NLP Sentiment":
    st.subheader("Analisis Sentimen Feedback")
    if data is None or "feedback_text" not in data.columns:
        st.warning("Perlu kolom 'feedback_text' di data.")
    else:
        analyzer = SentimentIntensityAnalyzer()
        data = data.copy()
        data["sentiment_score"] = data["feedback_text"].fillna("").apply(
            lambda x: analyzer.polarity_scores(str(x))["compound"]
        )
        st.session_state["data"] = data
        st.dataframe(data[["student_id","feedback_text","sentiment_score"]].head(30))

        st.markdown("#### Flag Risiko + Sentimen Negatif")

        # cek apakah pred_prob sudah ada
        if "pred_prob" in data.columns:
            flagged = data[(data["pred_prob"] >= 0.33) | (data["sentiment_score"] < -0.2)].copy()
            cols = ["student_id","pred_prob","sentiment_score","feedback_text"]
        else:
            flagged = data[data["sentiment_score"] < -0.2].copy()
            cols = ["student_id","sentiment_score","feedback_text"]

        st.dataframe(flagged[cols].head(30))

        bytes_xlsx = to_excel_bytes(flagged, sheet_name="Flagged")
        st.download_button(
            "Download Daftar Tindak Lanjut (Excel)",
            data=bytes_xlsx,
            file_name="flagged_followup.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


elif page == "Advisor Bot":
    st.subheader("Asisten Rekomendasi Intervensi")
    data = st.session_state.get("data")
    if data is None:
        st.warning("Prediksi dahulu agar bot dapat mempersonalisasi saran.")
    else:
        sid = st.selectbox("Pilih student_id", options=list(data["student_id"].unique()))
        row = data.set_index("student_id").loc[sid].to_dict()
        tips = advisor_rules(row)
        st.markdown("**Profil singkat:**")
        st.json({k: row.get(k) for k in ["gpa","attendance_rate","assignments_missed","economic_stress","peer_engagement","stress_level","pred_prob","sentiment_score"] if k in row})
        st.markdown("**Saran intervensi yang dipersonalisasi:**")
        for t in tips:
            st.write(f"- {t}")

        st.markdown("---")
        st.markdown("**Chat Sederhana (rule-based)**")
        user_msg = st.text_input("Tanya asisten (misal: 'saya stres dan ketinggalan tugas')")
        if st.button("Kirim"):
            response = []
            text = (user_msg or "").lower()

            if "stres" in text or "stress" in text:
                response.append("Coba atur jadwal belajar, lakukan teknik pernapasan 4-7-8, dan pertimbangkan konseling kampus.")

            if "tugas" in text or "ketinggalan" in text:
                response.append("Buat daftar tugas tertunggak dan minta prioritas dari dosen. Targetkan penyelesaian bertahap.")

            if "keuangan" in text or "biaya" in text or "ukt" in text:
                response.append("Hubungi bagian kemahasiswaan untuk info beasiswa/relaksasi UKT.")

            if "berat" in text or "sulit" in text or "materi" in text or "kuliah" in text:
                response.append("Bagi materi menjadi potongan kecil, buat jadwal belajar singkat tapi rutin, dan coba diskusi kelompok.")

            if not response:
                response.append("Tetap semangat! Jelaskan kendala utama Anda agar saya bisa memberi saran yang lebih spesifik.")

            st.success("Saran: " + " ".join(response))


elif page == "Admin":
    st.subheader("Arsip & Utilitas")
    model, feature_cols = load_model()
    if model is not None:
        st.write("Model dan fitur ditemukan.")
        with open(os.path.join(ARTIFACT_DIR, "model.pkl"), "rb") as f:
            st.download_button("Download model.pkl", data=f, file_name="model.pkl")
        with open(os.path.join(ARTIFACT_DIR, "feature_cols.json"), "rb") as f:
            st.download_button("Download feature_cols.json", data=f, file_name="feature_cols.json")
    else:
        st.info("Belum ada model tersimpan.")

    st.markdown("### Data Dictionary (contoh)")
    dd = pd.DataFrame({
        "column":["gpa","attendance_rate","lms_logins_last_30d","assignments_missed","economic_stress","peer_engagement","stress_level","feedback_text","dropout_label"],
        "type":["float (0–4)","float (0–1)","int","int","int (0=low,1=med,2=high)","float (0–1)","float (0–1)","text","0/1"],
        "description":[
            "Indeks Prestasi Kumulatif",
            "Persentase kehadiran",
            "Jumlah login LMS 30 hari",
            "Jumlah tugas yang terlewat",
            "Tekanan ekonomi",
            "Keterlibatan pergaulan",
            "Level stres self-report",
            "Umpan balik mahasiswa",
            "Label dropout (ground truth)"
        ]
    })
    st.dataframe(dd)

st.caption("© 2025 EduTrackAI Prototype — untuk keperluan edukasi dan percontohan.")
