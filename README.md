💳 Fraud Detection AI System (Explainable Machine Learning)

An end-to-end machine learning system for fraud detection built with Python, Streamlit, and SHAP.
The system detects fraudulent users based on transaction behavior and provides explainable AI insights for each prediction.

🚀 Project Overview

This project builds a production-style fraud detection pipeline that:

Aggregates raw transaction data at user level
Engineers behavioral fraud features
Trains a machine learning model for classification
Provides real-time fraud predictions
Explains predictions using SHAP (Explainable AI)
Offers a Streamlit dashboard for interactive analysis
Supports batch CSV uploads
Sends fraud alerts via email (optional production feature)
📊 Key Features
🧠 Machine Learning
Fraud classification model (Logistic Regression / XGBoost compatible)
Handles class imbalance using probability threshold tuning
Scalable feature engineering pipeline
⚙️ Feature Engineering
Total transaction amount per user
Average / max / min / std transaction values
Number of transactions per user
Unique merchant countries
Unique merchant categories
📈 Explainable AI (SHAP)
Global feature importance (what drives fraud overall)
Local explanations (why a user is flagged)
Waterfall plots for individual predictions
💻 Streamlit Dashboard
Interactive fraud detection UI
Multi-file CSV upload
Fraud threshold control slider
Real-time prediction visualization
Downloadable fraud reports
📧 Email Alerts (Optional)
Fraud detection alerts via SMTP
Rate-limited notifications
Secure .env configuration support
🏗️ System Architecture
Raw Data (CSV)
      ↓
Data Cleaning & Feature Engineering
      ↓
Aggregated User-Level Dataset
      ↓
Scaler + ML Model
      ↓
Fraud Probability Prediction
      ↓
Threshold-based Classification
      ↓
SHAP Explainability Layer
      ↓
Streamlit Dashboard + Email Alerts
📁 Project Structure
fraud-detection-system/
│
├── app.py                     # Streamlit application
├── fraud_model.pkl           # Trained ML model
├── scaler.pkl                # Feature scaler
├── features.pkl              # Feature list used in training
│
├── data/
│   ├── transactions.csv
│   ├── users.csv
│   ├── countries.csv
│   └── currency_details.csv
│
├── .env                      # Email configuration (NOT committed)
├── requirements.txt
└── README.md
⚙️ Installation
1️⃣ Clone Repository
git clone https://github.com/yourusername/fraud-detection-ai.git
cd fraud-detection-ai
2️⃣ Create Virtual Environment
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
3️⃣ Install Dependencies
pip install -r requirements.txt
📦 Requirements
streamlit
pandas
numpy
scikit-learn
xgboost
shap
matplotlib
joblib
python-dotenv
🔐 Environment Variables (.env)

Create a .env file:

SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
EMAIL_USER=your_email@gmail.com
EMAIL_PASSWORD=your_app_password
ALERT_RECEIVER=receiver_email@gmail.com
EMAIL_ENABLED=True
🚀 How to Run the App
streamlit run app.py

Then open:

http://localhost:8501
📊 Model Workflow
1. Data Aggregation

Transactions are grouped by USER_ID.

2. Feature Engineering

Behavioral features are created:

Spending behavior
Transaction frequency
Merchant diversity
Risk signals
3. Model Prediction

Model outputs:

Fraud Probability ∈ [0, 1]

Final decision:

Fraud = probability > threshold
🧠 Explainability (SHAP)

The system explains:

✔ Global Insights
Which features drive fraud overall
✔ Local Insights
Why a specific user is flagged

Example:

High transaction amount → increases fraud risk
High frequency → suspicious pattern
Merchant diversity → behavioral anomaly
📈 Example Outputs
Fraud Dashboard
Total Users: 8000+
Fraud Cases: dynamically detected
Probability distribution plot
SHAP Output
Feature contribution breakdown per user
📧 Email Alert System

When enabled:

Sends fraud alerts automatically
Includes user ID + probability
Rate-limited to prevent spam
⚠️ Known Limitations
Model depends heavily on feature quality
Requires good historical transaction data
Not real-time streaming (batch processing only)
Email system requires correct SMTP setup
🚀 Future Improvements
🔥 Advanced ML
XGBoost / LightGBM optimization
Probability calibration (Platt scaling)
🔥 Real-Time System
Kafka streaming pipeline
Live fraud detection engine
🔥 Deployment
Docker containerization
AWS / GCP deployment
CI/CD pipeline
🔥 Frontend Upgrade
React dashboard
Role-based access system