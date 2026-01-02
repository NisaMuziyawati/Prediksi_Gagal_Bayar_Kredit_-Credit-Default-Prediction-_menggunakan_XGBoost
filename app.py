import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# =========================
# GLOBAL STYLE
# =========================
sns.set_style("whitegrid")

st.set_page_config(
    page_title="Credit Default Prediction - XGBoost",
    layout="wide"
)

st.markdown(
    """
    <style>
    div.block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# TITLE
# =========================
st.title("Implementasi Ensemble Learning dengan XGBoost")
st.markdown("Dataset: **Credit Card Default (UCI Dataset)**")

# =========================
# LOAD MODEL
# =========================
booster = xgb.Booster()
booster.load_model("model/xgb_model.json")

# =========================
# UPLOAD DATA
# =========================
uploaded_file = st.sidebar.file_uploader(
    "Upload CreditCardClient.csv",
    type=["csv"]
)

if uploaded_file is None:
    st.warning("Silakan upload file CreditCardClient.csv")
    st.stop()

df = pd.read_csv(uploaded_file)
TARGET = "default.payment.next.month"

# =========================
# DATA PREVIEW
# =========================
st.subheader("Preview Dataset")
st.dataframe(df.head())

# =========================
# HITUNG METRIK MODEL (SATU KALI)
# =========================
X = df.drop(TARGET, axis=1)
y = df[TARGET]

import xgboost as xgb

dtest = xgb.DMatrix(X)

y_prob = booster.predict(dtest)
y_pred = (y_prob >= 0.5).astype(int)

cm = confusion_matrix(y, y_pred)
report = classification_report(y, y_pred, output_dict=True)

fpr, tpr, _ = roc_curve(y, y_prob)
roc_auc = roc_auc_score(y, y_prob)

# =========================
# 1️⃣ EDA
# =========================
st.subheader("1️⃣ Exploratory Data Analysis (EDA)")
st.divider()

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Distribusi Kelas Target")
    fig, ax = plt.subplots(figsize=(5,4))
    sns.countplot(x=TARGET, data=df, ax=ax)
    st.pyplot(fig)
    plt.close()

with col2:
    st.markdown("#### Proporsi Kelas Target")
    st.dataframe(df[TARGET].value_counts(normalize=True).rename("Proporsi"))

st.divider()

col3, col4 = st.columns(2)

with col3:
    st.markdown("#### Distribution Plot (LIMIT_BAL)")
    fig, ax = plt.subplots(figsize=(5,4))
    sns.histplot(df["LIMIT_BAL"], kde=True, ax=ax)
    st.pyplot(fig)
    plt.close()

with col4:
    st.markdown("#### Scatter Plot LIMIT_BAL vs AGE")
    fig, ax = plt.subplots(figsize=(5,4))
    sns.scatterplot(
        x=df["LIMIT_BAL"],
        y=df["AGE"],
        hue=df[TARGET],
        alpha=0.6,
        ax=ax
    )
    st.pyplot(fig)
    plt.close()

st.divider()

st.markdown("#### Korelasi Antar Fitur")
fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)
plt.close()

# =========================
# 2️⃣ EVALUASI MODEL
# =========================
st.subheader("2️⃣ Evaluasi Model XGBoost")
st.divider()

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Confusion Matrix")
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)
    plt.close()

with col2:
    st.markdown("#### ROC Curve")
    fig, ax = plt.subplots(figsize=(4,3))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax.plot([0,1], [0,1], linestyle="--")
    ax.legend()
    st.pyplot(fig)
    plt.close()

st.divider()

st.markdown("#### Classification Report")
st.dataframe(pd.DataFrame(report).transpose())

# =========================
# 3️⃣ FEATURE IMPORTANCE
# =========================
st.subheader("3️⃣ Feature Importance (WAJIB)")
st.divider()

fig, ax = plt.subplots(figsize=(8,5))
xgb.plot_importance(
    booster,
    max_num_features=10,
    importance_type="gain",
    ax=ax
)
ax.set_title("10 Fitur Terpenting Model XGBoost")
st.pyplot(fig)
plt.close()

# =========================
# 4️⃣ PREDIKSI MANUAL
# =========================
st.subheader("4️⃣ Prediksi Manual 1 Nasabah")
st.divider()

mode = st.radio(
    "Mode Input",
    ["Manual", "Contoh Gagal Bayar", "Contoh Lolos Bayar"]
)

feature_cols = X.columns.tolist()
input_dict = {}

for col in feature_cols:

    if mode == "Contoh Gagal Bayar":
        contoh = {
            "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 1, "AGE": 45,
            "PAY_0": 3, "PAY_2": 2, "PAY_3": 2, "PAY_4": 1, "PAY_5": 1, "PAY_6": 0,
            "BILL_AMT1": 80000, "BILL_AMT2": 75000, "BILL_AMT3": 70000,
            "BILL_AMT4": 65000, "BILL_AMT5": 60000, "BILL_AMT6": 55000,
            "PAY_AMT1": 1000, "PAY_AMT2": 1000, "PAY_AMT3": 1000,
            "PAY_AMT4": 1000, "PAY_AMT5": 1000, "PAY_AMT6": 1000
        }
        input_dict[col] = contoh.get(col, 0)

    elif mode == "Contoh Lolos Bayar":
        contoh = {
            "LIMIT_BAL": 300000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 2, "AGE": 30,
            "PAY_0": -1, "PAY_2": -1, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": 30000, "BILL_AMT2": 28000, "BILL_AMT3": 26000,
            "BILL_AMT4": 24000, "BILL_AMT5": 22000, "BILL_AMT6": 20000,
            "PAY_AMT1": 30000, "PAY_AMT2": 28000, "PAY_AMT3": 26000,
            "PAY_AMT4": 24000, "PAY_AMT5": 22000, "PAY_AMT6": 20000
        }
        input_dict[col] = contoh.get(col, 0)

    else:
        input_dict[col] = st.number_input(col, value=0)

# =========================
# THRESHOLD
# =========================
threshold = st.slider(
    "Threshold Risiko",
    0.1, 0.9, 0.3, 0.05
)

# =========================
# PREDIKSI
# =========================
if st.button("🔮 Prediksi Risiko Kredit"):
    input_df = pd.DataFrame([input_dict])

    dmatrix = xgb.DMatrix(input_df)
    prob = float(booster.predict(dmatrix)[0])
    pred = 1 if prob >= threshold else 0

    if pred == 1:
        st.error(f"⚠️ RISIKO GAGAL BAYAR\n\nProbabilitas: {prob:.2%}")
    else:
        st.success(f"✅ BERPOTENSI LANCAR BAYAR\n\nProbabilitas: {prob:.2%}")

    fig, ax = plt.subplots(figsize=(4,4))
    ax.bar(["Lancar", "Gagal"], [1-prob, prob])
    ax.set_ylim(0,1)
    ax.set_ylabel("Probabilitas")
    st.pyplot(fig)
    plt.close()
