# XAUUSD AI Prediction Terminal

A full-stack, automated Machine Learning pipeline that predicts the short-term directional movement of Gold (XAUUSD), featuring a premium, real-time SaaS dashboard.

## 🚀 Executive Summary
This project bridges the gap between raw financial data and actionable business intelligence. It features a decoupled architecture: a background worker continuously fetches live market data and generates AI predictions, while a modern Streamlit dashboard visualizes these insights in real-time for stakeholders.

## 🛠️ Tech Stack
- **Data Source:** MetaTrader 5 (MT5) Python API
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (Random Forest Classifier)
- **Dashboard & UI:** Streamlit, Plotly, FontAwesome
- **Environment:** Python 3.10, Anaconda

## 📂 Project Architecture
- `src/01_data_and_features.ipynb`: Data fetching, cleaning, and feature engineering.
- `src/02_train_model.ipynb`: Model training, evaluation, and serialization.
- `src/04_live_predictor.py`: The background automation script (The Engine).
- `app.py`: The interactive, premium Streamlit dashboard (The Storefront).

## ⚙️ How to Run

### Prerequisites
- MetaTrader 5 desktop app open and logged into a Demo account.
- XAUUSD must be visible in the MT5 Market Watch window.

### 1. Train the Model
Run the Jupyter Notebooks in `src/` in order (`01...` then `02...`) to generate the training data and save the AI model.

### 2. Start the Live Worker (The Engine)
Open a terminal and run the background prediction script:

## 📸 Dashboard Preview
<img width="671" height="401" alt="Screenshot 2026-11-27 175158" src="https://github.com/user-attachments/assets/7ec4dcd6-4bf8-45e1-b644-c7013b50a093" />

**Real-time KPIs and AI Signals:**
<img width="671" height="322" alt="Screenshot 2026-11-27 175208" src="https://github.com/user-attachments/assets/b1f444bc-9555-4f44-8c63-4190254bb367" />

**Interactive Charts and Live Logs:**
<img width="703" height="275" alt="Screenshot 2026-11-27 175215" src="https://github.com/user-attachments/assets/7a299e21-3764-4200-9891-1f6218c4f520" />
<img width="671" height="322" alt="Screenshot 2026-11-27 175208" src="https://github.com/user-attachments/assets/ec0a4ba8-92da-497f-966c-f1e3ca613fc4" />


