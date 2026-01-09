import streamlit as st
import numpy as np
import joblib

kmeans = joblib.load("cluster_model.pkl")
scaler = joblib.load("scaler.pkl")
mapping = joblib.load("cluster_mapping.pkl")

st.title("Clustering Penggunaan Sepeda")

casual = st.number_input("Casual", min_value=0, step=10)
registered = st.number_input("Registered", min_value=0, step=10)

cnt = casual + registered
st.write(f"Total Pengguna (cnt): {cnt}")

if st.button("Cek Cluster"):
    data = np.array([[casual, registered]])
    data_scaled = scaler.transform(data)
    cluster = kmeans.predict(data_scaled)[0]
    label = mapping[cluster]

    st.success(f"Hasil Clustering: **{label}**")
