import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# =========================
# LOAD DATA (FIXED PATH)
# =========================
def load_data(filename):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, filename)
    return pd.read_csv(file_path)


# =========================
# RFM FEATURE ENGINEERING
# =========================
def create_rfm(df):
    df = df.copy()

    df["TransactionStartTime"] = pd.to_datetime(df["TransactionStartTime"])

    snapshot_date = df["TransactionStartTime"].max()

    rfm = df.groupby("CustomerId").agg({
        "TransactionStartTime": lambda x: (snapshot_date - x.max()).days,
        "TransactionId": "count",
        "Value": "sum"
    })

    rfm.columns = ["Recency", "Frequency", "Monetary"]

    return rfm


# =========================
# PROXY TARGET CREATION
# =========================
def create_rfm_with_target(df):
    rfm = create_rfm(df)

    # reduce leakage
    features = rfm[["Recency", "Frequency"]]

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    cluster_summary = rfm.groupby("Cluster").mean()

    high_risk_cluster = cluster_summary["Recency"].idxmax()

    rfm["is_high_risk"] = rfm["Cluster"].apply(
        lambda x: 1 if x == high_risk_cluster else 0
    )

    return rfm