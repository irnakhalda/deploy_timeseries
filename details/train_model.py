import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# === 1. Load dataset ===
data_path = 'data/NO2_Sumenep.csv'
data = pd.read_csv(data_path)

# === 2. Konversi kolom waktu ===
data['time'] = pd.to_datetime(data['time'], errors='coerce')
data = data.dropna(subset=['time'])

# === 3. Tangani nilai kosong dan tipe data ===
data['NO2'] = pd.to_numeric(data['NO2'], errors='coerce')
data = data.dropna(subset=['NO2'])

# === 4. Ekstrak fitur waktu tambahan (hour dan dayofyear) ===
data['hour'] = data['time'].dt.hour
data['dayofyear'] = data['time'].dt.dayofyear
data['time_numeric'] = (data['time'] - data['time'].min()).dt.total_seconds()

# Gunakan lebih dari 1 fitur agar KNN bisa belajar pola waktu harian
X = data[['time_numeric', 'hour', 'dayofyear']]
y = data['NO2']

# === 5. Normalisasi data ===
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# === 6. Split data latih dan uji ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# === 7. Latih model KNN ===
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)

# === 8. Evaluasi model ===
y_pred = knn.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("✅ Model KNN berhasil dilatih tanpa error!")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R² Score: {r2:.4f}")
print(f"Jumlah data setelah dibersihkan: {len(data)} baris")

# === 9. Simpan model dan scaler ===
os.makedirs('model', exist_ok=True)
joblib.dump(knn, 'model/knn_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

print("📁 Model dan scaler telah disimpan di folder 'model/'")
