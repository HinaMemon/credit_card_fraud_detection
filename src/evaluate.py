# evaluate.py
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

def evaluate_model(model, X_test, y_test, model_name):
    print(f"\n📊 Evaluating {model_name} Model...")

    # Predict values
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✔ Accuracy: {accuracy:.4f}")

    # Classification Report
    class_report = classification_report(y_test, y_pred)

    # Confusion Matrix
    conf_matrix = confusion_matrix(y_test, y_pred)

    # Save Results
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RESULTS_DIR = os.path.join(BASE_DIR, "results")

    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    result_file = os.path.join(RESULTS_DIR, f"{model_name}_evaluation.txt")

    with open(result_file, "w") as f:
        f.write(f"Model Evaluation: {model_name}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(class_report)
        f.write("\nConfusion Matrix:\n")
        f.write(np.array2string(conf_matrix))

    print(f"📁 Evaluation report saved: {result_file}")
    print(f"📌 {model_name} evaluation completed.\n")
