# main.py
import tkinter as tk
from tkinter import messagebox
import pickle
import os

# =========================
# Correct Paths for Models
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

rf_model_path = os.path.join(MODEL_DIR, "random_forest.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

# Load Random Forest model
try:
    with open(rf_model_path, "rb") as f:
        rf_model = pickle.load(f)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Random Forest model not found! Expected at: {rf_model_path}. "
        f"Run model_train.py first."
    )

# Load StandardScaler
try:
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Scaler not found! Expected at: {scaler_path}. Run model_train.py first."
    )

# =========================
# GUI Setup
# =========================
root = tk.Tk()
root.title("Credit Card Fraud Detection System")
root.geometry("950x650")
root.configure(bg="#e8f4fc")

# Title
title_label = tk.Label(
    root,
    text="Credit Card Fraud Detection",
    font=("Helvetica", 22, "bold"),
    bg="#e8f4fc",
    fg="#003366"
)
title_label.pack(pady=20)

# =========================
# Features in Table Layout (4 columns)
# =========================
features = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount"
]

entries = {}

# Frame for table
table_frame = tk.Frame(root, bg="#e8f4fc")
table_frame.pack(pady=10)

cols = 4  # number of feature columns
for i, feature in enumerate(features):
    row = i // cols
    col = (i % cols) * 2  # 2 columns per feature: label + entry

    # Label
    lbl = tk.Label(
        table_frame,
        text=feature,
        font=("Helvetica", 12, "bold"),
        bg="#e8f4fc",
        fg="#004080"
    )
    lbl.grid(row=row, column=col, padx=5, pady=5, sticky="e")

    # Entry
    entry = tk.Entry(
        table_frame,
        font=("Helvetica", 12),
        width=15,
        bg="#ffffff",
        fg="#003366",
        relief="groove"
    )
    entry.insert(0, "0.0")  # default value
    entry.grid(row=row, column=col+1, padx=5, pady=5)
    entries[feature] = entry

# =========================
# Predict Function
# =========================
def predict_fraud():
    try:
        # Read values from all input fields
        values = [float(entries[feat].get()) for feat in features]

        # Scale input
        scaled = scaler.transform([values])

        # Predict using Random Forest
        prediction = rf_model.predict(scaled)[0]

        # Show result
        result_text = "⚠ Fraudulent Transaction" if prediction == 1 else "✔ Legitimate Transaction"
        messagebox.showinfo("Prediction Result", result_text)

    except ValueError:
        messagebox.showerror("Invalid Input", "Please enter numeric values only.")

# =========================
# Predict Button
# =========================
predict_btn = tk.Button(
    root,
    text="Predict Fraud",
    font=("Helvetica", 16, "bold"),
    bg="#28a745",
    fg="white",
    width=20,
    command=predict_fraud
)
predict_btn.pack(pady=30)

# Footer
footer = tk.Label(
    root,
    text="Developed by Hina Memon",
    font=("Helvetica", 10),
    bg="#e8f4fc",
    fg="#666666"
)
footer.pack(pady=10)

root.mainloop()
