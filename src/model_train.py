# model_train.py
import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from preprocess import load_and_preprocess

def train_and_save_models():
    print("📌 Loading and preprocessing dataset...")
    X_train, X_test, y_train, y_test = load_and_preprocess()

    print("📌 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(BASE_DIR, "models")

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    print("⚡ Training Logistic Regression (fast mode)...")
    log_model = LogisticRegression(max_iter=300, solver="lbfgs")
    log_model.fit(X_train_scaled, y_train)

    print("⚡ Training Random Forest (fast mode)...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        n_jobs=-1,
        random_state=42
    )
    rf_model.fit(X_train_scaled, y_train)

    # Save both models
    with open(os.path.join(MODEL_DIR, "logistic_model.pkl"), "wb") as f:
        pickle.dump(log_model, f)

    with open(os.path.join(MODEL_DIR, "random_forest.pkl"), "wb") as f:
        pickle.dump(rf_model, f)

    print("\n🎉 Models trained and saved successfully!")
    print(f"📁 Saved in: {MODEL_DIR}")

if __name__ == "__main__":
    train_and_save_models()

