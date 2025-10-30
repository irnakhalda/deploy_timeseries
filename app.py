import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from details.utils import preprocess_input

# ===============================
# Load model dan scaler
# ===============================
model = joblib.load('model/knn_model.pkl')
scaler = joblib.load('model/scaler.pkl')

# ===============================
# Konfigurasi Halaman
# ===============================
st.set_page_config(
    page_title="Prediksi Kadar NO₂ - KNN",
    page_icon="🌫️",
    layout="wide"
)

st.title("🌫️ Prediksi Kadar NO₂ Menggunakan KNN")
st.write("Aplikasi ini memprediksi kadar NO₂ berdasarkan waktu pengamatan dan menampilkan evaluasi model.")

st.divider()

# ===============================
# Bagian 1 — Prediksi ke Depan
# ===============================
st.subheader("📅 Prediksi Kadar NO₂ 7 Hari ke Depan")

col1, col2 = st.columns([2, 1])
with col1:
    start_date = st.date_input(
        "Pilih Tanggal Awal Prediksi",
        pd.Timestamp.now().date()
    )
with col2:
    pred_days = st.slider("Rentang Prediksi (hari ke depan)", 1, 7, 7)

predict_button = st.button("🔍 Prediksi 7 Hari ke Depan")

if predict_button:
    try:
        # Membuat rentang waktu dari tanggal awal ke beberapa hari ke depan
        time_range = pd.date_range(start=start_date, periods=pred_days, freq='D')

        # Membuat DataFrame untuk diproses
        df_future = pd.DataFrame({'time': time_range})

        # Ubah waktu ke fitur numerik sesuai preprocessing
        df_future_processed = preprocess_input(df_future)

        # Prediksi kadar NO₂
        predictions = model.predict(df_future_processed)

        # Tampilkan hasil dalam tabel
        st.write("### 📊 Hasil Prediksi")
        results_df = pd.DataFrame({
            'Tanggal': time_range,
            'Perkiraan NO₂ (µg/m³)': predictions
        })
        st.dataframe(results_df.style.format({'Perkiraan NO₂ (µg/m³)': '{:.2f}'}), use_container_width=True)

        # Grafik prediksi ke depan
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(results_df['Tanggal'], results_df['Perkiraan NO₂ (µg/m³)'], marker='o', linestyle='-', color='teal')
        ax.set_title(f"Prediksi Kadar NO₂ untuk {pred_days} Hari ke Depan")
        ax.set_xlabel("Tanggal")
        ax.set_ylabel("Kadar NO₂ (µg/m³)")
        ax.grid(True)
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

st.divider()

# ===============================
# Bagian 2 — Evaluasi Model
# ===============================
st.subheader("📊 Evaluasi Model KNN")

data = pd.read_csv('data/NO2_Sumenep.csv')
data['time'] = pd.to_datetime(data['time'], errors='coerce')
data['NO2'] = pd.to_numeric(data['NO2'], errors='coerce')
data = data.dropna(subset=['time', 'NO2'])

# Buat fitur waktu seperti saat training
data['hour'] = data['time'].dt.hour
data['dayofyear'] = data['time'].dt.dayofyear
data['time_numeric'] = (data['time'] - data['time'].min()).dt.total_seconds()

X = data[['time_numeric', 'hour', 'dayofyear']]
y = data['NO2']

# Normalisasi dengan scaler
X_scaled = scaler.transform(X)
y_pred = model.predict(X_scaled)

# Hilangkan nilai NaN
mask = (~pd.isna(y)) & (~pd.isna(y_pred))
y, y_pred = y[mask], y_pred[mask]

# Hitung metrik
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)
mape = mean_absolute_percentage_error(y, y_pred) * 100

# Tampilkan metrik
col1, col2, col3 = st.columns(3)
col1.metric("📉 MSE", f"{mse:.2f}")
col2.metric("📈 R²", f"{r2:.3f}")
col3.metric("📊 MAPE (%)", f"{mape:.2f}%")

# Grafik aktual vs prediksi
st.subheader("📈 Grafik Prediksi vs Aktual")
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(data['time'], y, label='Aktual', linewidth=2)
ax.plot(data['time'], y_pred, label='Prediksi (KNN)', linestyle='--')
ax.set_xlabel("Waktu")
ax.set_ylabel("Kadar NO₂ (µg/m³)")
ax.legend()
ax.grid(True)
st.pyplot(fig)

st.divider()
st.caption("Oleh Irna Khalda Luqyana — KNN Regressor untuk Prediksi Kadar NO₂")
