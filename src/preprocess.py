
# preprocess.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def load_and_preprocess():
    print("📌 Loading dataset...")

    # Build correct dataset path
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    print("📌 Dataset loaded successfully!")
    print("📌 Preprocessing dataset...")

    # Separate features and label
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Apply SMOTE only on training data
    print("📌 Applying SMOTE to balance fraud samples...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print("📌 Preprocessing completed.\n")

    return X_train_resampled, X_test, y_train_resampled, y_test
