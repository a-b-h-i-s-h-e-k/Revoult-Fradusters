import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import smtplib
import os
import time
from email.mime.text import MIMEText
from dotenv import load_dotenv

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Fraud AI Platform", layout="wide")

# =========================================================
# LOGIN SYSTEM (FIXED)
# =========================================================
users = {"admin": "1234"}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

st.sidebar.title("🔐 Login")

username = st.sidebar.text_input("Username")
password = st.sidebar.text_input("Password", type="password")

if st.sidebar.button("Login"):
    if username in users and password == users[username]:
        st.session_state.logged_in = True
        st.sidebar.success("Login successful")
    else:
        st.sidebar.error("Invalid credentials")

if not st.session_state.logged_in:
    st.stop()

# =========================================================
# LOAD MODELS
# =========================================================
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

# =========================================================
# EMAIL CONFIG (PRODUCTION SAFE)
# =========================================================
load_dotenv()

SMTP_SERVER = os.getenv("SMTP_SERVER")
SMTP_PORT = int(os.getenv("SMTP_PORT", 587))
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
ALERT_RECEIVER = os.getenv("ALERT_RECEIVER")
EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "False") == "True"

_last_email_time = 0
EMAIL_COOLDOWN = 10

def send_email(user_id, prob):

    global _last_email_time

    if not EMAIL_ENABLED:
        return

    if time.time() - _last_email_time < EMAIL_COOLDOWN:
        return

    try:
        msg = MIMEText(
            f"🚨 FRAUD ALERT\n\nUser: {user_id}\nProbability: {prob:.4f}"
        )

        msg["Subject"] = "Fraud Alert"
        msg["From"] = EMAIL_USER
        msg["To"] = ALERT_RECEIVER

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_USER, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()

        _last_email_time = time.time()

    except Exception as e:
        st.warning("Email sending failed (check config)")
        print(e)

# =========================================================
# FEATURE ENGINEERING
# =========================================================
def create_features(df):

    agg = df.groupby("USER_ID").agg(
        total_amount=("AMOUNT_USD", "sum"),
        avg_amount=("AMOUNT_USD", "mean"),
        max_amount=("AMOUNT_USD", "max"),
        min_amount=("AMOUNT_USD", "min"),
        std_amount=("AMOUNT_USD", "std"),
        num_transactions=("AMOUNT_USD", "count"),
        num_unique_countries=("MERCHANT_COUNTRY", "nunique"),
        num_unique_merchants=("MERCHANT_CATEGORY", "nunique"),
    ).reset_index()

    agg["std_amount"] = agg["std_amount"].fillna(0)

    return agg

# =========================================================
# UI
# =========================================================
st.title("💳 Fraud Detection AI Platform")
st.markdown("Explainable AI Fraud Detection System")

uploaded_files = st.file_uploader(
    "Upload CSV files",
    type=["csv"],
    accept_multiple_files=True
)

# SAFE DEFAULT THRESHOLD
threshold = st.slider("🚨 Fraud Threshold", 0.1, 0.9, 0.5)

email_alerts = st.checkbox("📧 Enable Email Alerts")

# =========================================================
# MAIN PIPELINE
# =========================================================
if uploaded_files:

    df = pd.concat([pd.read_csv(f) for f in uploaded_files])

    st.subheader("📄 Raw Data")
    st.write(df.head())

    # feature engineering
    user_df = create_features(df)

    st.subheader("⚙️ Engineered Features")
    st.write(user_df.head())

    # align features properly
    X = pd.DataFrame(0, index=user_df.index, columns=features)

    for col in user_df.columns:
        if col in X.columns:
            X[col] = user_df[col]

    # scale
    X_scaled = scaler.transform(X)

    # predictions
    probs = model.predict_proba(X_scaled)[:, 1]

    # FIX: avoid over-prediction bug
    probs = np.clip(probs, 0, 1)

    preds = (probs > threshold).astype(int)

    user_df["fraud_probability"] = probs
    user_df["fraud_prediction"] = preds

    # debug stats (IMPORTANT)
    st.subheader("📊 Probability Stats")
    st.write(pd.Series(probs).describe())

    # email alerts
    if email_alerts:
        for i in range(len(user_df)):
            if preds[i] == 1:
                send_email(user_df["USER_ID"].iloc[i], probs[i])

    # dashboard
    st.subheader("📊 Results")
    st.dataframe(user_df)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Users", len(user_df))

    with col2:
        st.metric("Fraud Cases", int(preds.sum()))

    # distribution
    st.subheader("📈 Fraud Distribution")

    fig, ax = plt.subplots()
    pd.Series(preds).value_counts().plot(kind="bar", ax=ax)
    st.pyplot(fig)

    # =====================================================
    # SHAP EXPLANATION
    # =====================================================
    st.subheader("🧠 SHAP Explainability")

    explainer = shap.Explainer(model)
    shap_values = explainer(X_scaled)

    st.write("📊 Global Feature Importance")

    fig2, ax2 = plt.subplots()
    shap.plots.bar(shap_values, show=False)
    st.pyplot(fig2)

    st.write("🔍 Individual Explanation")

    idx = st.slider("Select User", 0, len(user_df)-1, 0)

    fig3, ax3 = plt.subplots()
    shap.plots.waterfall(shap_values[idx], show=False)
    st.pyplot(fig3)

    # =====================================================
    # DOWNLOAD
    # =====================================================
    st.subheader("📥 Download Report")

    csv = user_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download CSV",
        csv,
        "fraud_results.csv",
        "text/csv"
    )

else:
    st.info("Upload CSV files to start")













# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import shap
# import matplotlib.pyplot as plt
# import smtplib
# import os
# import time
# from email.mime.text import MIMEText
# from dotenv import load_dotenv

# # =========================================================
# # PAGE CONFIG
# # =========================================================
# st.set_page_config(page_title="Fraud AI Platform", layout="wide")

# # =========================================================
# # LOGIN SYSTEM
# # =========================================================
# users = {"admin": "1234"}

# st.sidebar.title("🔐 Login")

# username = st.sidebar.text_input("Username")
# password = st.sidebar.text_input("Password", type="password")

# if "logged_in" not in st.session_state:
#     st.session_state.logged_in = False

# if st.sidebar.button("Login"):
#     if username in users and username[username] if False else username in users and users[username] == password:
#         st.session_state.logged_in = True
#         st.sidebar.success("Login successful")
#     else:
#         st.sidebar.error("Invalid credentials")

# if not st.session_state.logged_in:
#     st.stop()

# # =========================================================
# # LOAD MODEL ARTIFACTS
# # =========================================================
# model = joblib.load("fraud_model.pkl")
# scaler = joblib.load("scaler.pkl")
# features = joblib.load("features.pkl")

# # =========================================================
# # ENV CONFIG (EMAIL)
# # =========================================================
# load_dotenv()

# SMTP_SERVER = os.getenv("SMTP_SERVER")
# SMTP_PORT = int(os.getenv("SMTP_PORT", 587))
# EMAIL_USER = os.getenv("EMAIL_USER")
# EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
# ALERT_RECEIVER = os.getenv("ALERT_RECEIVER")
# EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "False") == "True"

# _last_email_time = 0
# EMAIL_COOLDOWN = 10  # seconds

# # =========================================================
# # EMAIL FUNCTION (PRODUCTION READY)
# # =========================================================
# def send_email(user_id, prob):

#     global _last_email_time

#     if not EMAIL_ENABLED:
#         return

#     # rate limiting
#     if time.time() - _last_email_time < EMAIL_COOLDOWN:
#         return

#     try:
#         msg = MIMEText(
#             f"""
# 🚨 FRAUD ALERT 🚨

# User ID: {user_id}
# Fraud Probability: {prob:.2f}

# Auto-generated alert from Fraud Detection System.
# """
#         )

#         msg["Subject"] = "Fraud Detection Alert"
#         msg["From"] = EMAIL_USER
#         msg["To"] = ALERT_RECEIVER

#         server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
#         server.starttls()
#         server.login(EMAIL_USER, EMAIL_PASSWORD)
#         server.send_message(msg)
#         server.quit()

#         _last_email_time = time.time()

#     except Exception as e:
#         print("[EMAIL ERROR]", e)

# # =========================================================
# # FEATURE ENGINEERING
# # =========================================================
# def create_features(df):

#     agg = df.groupby("USER_ID").agg(
#         total_amount=("AMOUNT_USD", "sum"),
#         avg_amount=("AMOUNT_USD", "mean"),
#         max_amount=("AMOUNT_USD", "max"),
#         min_amount=("AMOUNT_USD", "min"),
#         std_amount=("AMOUNT_USD", "std"),
#         num_transactions=("AMOUNT_USD", "count"),
#         num_unique_countries=("MERCHANT_COUNTRY", "nunique"),
#         num_unique_merchants=("MERCHANT_CATEGORY", "nunique"),
#     ).reset_index()

#     agg["std_amount"] = agg["std_amount"].fillna(0)

#     return agg

# # =========================================================
# # UI HEADER
# # =========================================================
# st.title("💳 Fraud Detection AI Platform")
# st.markdown("Enterprise-grade fraud detection with explainable AI (SHAP)")

# # =========================================================
# # CONTROLS
# # =========================================================
# uploaded_files = st.file_uploader(
#     "Upload Transaction CSV Files",
#     type=["csv"],
#     accept_multiple_files=True
# )

# threshold = st.slider("🚨 Fraud Threshold", 0.0, 1.0, 0.5)

# email_alerts = st.checkbox("📧 Enable Email Alerts")

# # =========================================================
# # MAIN PIPELINE
# # =========================================================
# if uploaded_files:

#     # load multiple files
#     df = pd.concat([pd.read_csv(f) for f in uploaded_files])

#     st.subheader("📄 Raw Data")
#     st.write(df.head())

#     # feature engineering
#     user_df = create_features(df)

#     st.subheader("⚙️ Engineered Features")
#     st.write(user_df.head())

#     # align features
#     X = pd.DataFrame(columns=features)
#     X = X.reindex(columns=features, fill_value=0)

#     for col in user_df.columns:
#         if col in X.columns:
#             X[col] = user_df[col]

#     # scale
#     X_scaled = scaler.transform(X)

#     # predictions
#     probs = model.predict_proba(X_scaled)[:, 1]
#     preds = (probs > threshold).astype(int)

#     user_df["fraud_probability"] = probs
#     user_df["fraud_prediction"] = preds

#     # email alerts
#     if email_alerts:
#         for i in range(len(user_df)):
#             if user_df["fraud_prediction"].iloc[i] == 1:
#                 send_email(
#                     user_df["USER_ID"].iloc[i],
#                     user_df["fraud_probability"].iloc[i]
#                 )

#     # dashboard
#     st.subheader("📊 Fraud Results")
#     st.dataframe(user_df)

#     col1, col2 = st.columns(2)

#     with col1:
#         st.metric("Total Users", len(user_df))

#     with col2:
#         st.metric("Fraud Cases", int(user_df["fraud_prediction"].sum()))

#     # chart
#     st.subheader("📈 Fraud Distribution")

#     fig, ax = plt.subplots()
#     user_df["fraud_prediction"].value_counts().plot(kind="bar", ax=ax)
#     st.pyplot(fig)

#     # =====================================================
#     # SHAP GLOBAL EXPLANATION
#     # =====================================================
#     st.subheader("📊 Global Fraud Drivers (SHAP)")

#     explainer = shap.Explainer(model)
#     shap_values = explainer(X_scaled)

#     fig2, ax2 = plt.subplots()
#     shap.plots.bar(shap_values, show=False)
#     st.pyplot(fig2)

#     # =====================================================
#     # SHAP LOCAL EXPLANATION
#     # =====================================================
#     st.subheader("🧠 Why this user is flagged (SHAP)")

#     idx = st.slider("Select User Index", 0, len(user_df)-1, 0)

#     fig3, ax3 = plt.subplots()
#     shap.plots.waterfall(shap_values[idx], show=False)
#     st.pyplot(fig3)

#     # =====================================================
#     # DOWNLOAD
#     # =====================================================
#     st.subheader("📥 Download Report")

#     csv = user_df.to_csv(index=False).encode("utf-8")

#     st.download_button(
#         "Download CSV",
#         csv,
#         "fraud_results.csv",
#         "text/csv"
#     )

# else:
#     st.info("Upload CSV files to start fraud detection")


# # users = {"admin": "1234"}



