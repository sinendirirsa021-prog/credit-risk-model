import os
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from data_processing import load_data, create_rfm_with_target


# =========================
# MLflow SETUP (IMPORTANT)
# =========================
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("credit-risk-model")


# =========================
# LOAD DATA
# =========================
df = load_data(os.path.join("data", "raw", "data.csv"))
rfm = create_rfm_with_target(df)

X = rfm[["Recency", "Frequency", "Monetary"]]
y = rfm["is_high_risk"]


# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# LOGISTIC REGRESSION RUN
# =========================
with mlflow.start_run(run_name="Logistic_Regression"):

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_prob = lr.predict_proba(X_test)[:, 1]

    lr_auc = roc_auc_score(y_test, lr_prob)

    print("\nLOGISTIC REGRESSION REPORT")
    print(classification_report(y_test, lr_pred))
    print("LR ROC-AUC:", lr_auc)

    mlflow.log_metric("roc_auc", lr_auc)
    mlflow.sklearn.log_model(lr, "logistic_model")


# =========================
# RANDOM FOREST RUN
# =========================
with mlflow.start_run(run_name="Random_Forest"):

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]

    rf_auc = roc_auc_score(y_test, rf_prob)

    print("\nRANDOM FOREST REPORT")
    print(classification_report(y_test, rf_pred))
    print("RF ROC-AUC:", rf_auc)

    mlflow.log_metric("roc_auc", rf_auc)
    mlflow.sklearn.log_model(rf, "rf_model")

    import joblib

joblib.dump(rf, "model.pkl")