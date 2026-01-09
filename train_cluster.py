import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

# Load data
df = pd.read_csv("day.csv")

# Gunakan fitur TANPA cnt
X = df[['casual', 'registered']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['cluster'] = clusters

# Mapping cluster berdasarkan total pengguna
df['cnt'] = df['casual'] + df['registered']
cluster_means = df.groupby('cluster')['cnt'].mean().sort_values()

mapping = {
    cluster_means.index[0]: 'Sepi',
    cluster_means.index[1]: 'Normal',
    cluster_means.index[2]: 'Ramai'
}

# Simpan model
joblib.dump(kmeans, "cluster_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(mapping, "cluster_mapping.pkl")

print("MODEL CLUSTER FINAL BERHASIL")
print(mapping)
