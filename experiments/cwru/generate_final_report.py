
"""Generate a detailed report for the frozen MachineGuard model on Load 3.

This script does not train or modify the model.
It performs inference again and saves the resulting report and predictions.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from machineguard.config import (
    CLASS_ORDER,
    FINAL_MODEL_FILE,
    LOCKBOX_LOAD_HP,
)
from machineguard.data.recording_table import load_window_table
from machineguard.features.screening import require_complete
from machineguard.models.final_model import load_model_bundle


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "final_model_load3"


def main():
    bundle = load_model_bundle(FINAL_MODEL_FILE)

    feature_names = bundle["features"]
    window_size = bundle["window_size"]

    # Load the same feature table used by the existing evaluation pipeline.
    window_table = load_window_table(feature_names, window_size)

    # Isolate Load 3. Other loads must not enter this report.
    test_data = window_table[
        window_table["load_hp"] == LOCKBOX_LOAD_HP
    ].copy()

    require_complete(test_data, feature_names)

    # Use the saved frozen model. No training or tuning takes place.
    true_labels = test_data["fault_type"]
    predicted_labels = bundle["model"].predict(
        test_data[feature_names]
    )

    # Calculate metrics.
    accuracy = accuracy_score(true_labels, predicted_labels)
    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=CLASS_ORDER,
        average="weighted",
        zero_division=0,
    )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=CLASS_ORDER,
    )

    class_report = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        zero_division=0,
    )

    report_dict = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        zero_division=0,
        output_dict=True,
    )

    # Calculate the number of fault windows predicted as Normal.
    normal_index = CLASS_ORDER.index("Normal")

    faults_called_normal = sum(
        matrix[row, normal_index]
        for row in range(len(CLASS_ORDER))
        if row != normal_index
    )

    # Find the exact types of classification errors.
    errors = []

    for true_index, true_class in enumerate(CLASS_ORDER):
        for predicted_index, predicted_class in enumerate(CLASS_ORDER):
            count = int(matrix[true_index, predicted_index])

            if true_class != predicted_class and count > 0:
                errors.append(
                    f"{true_class} -> {predicted_class}: {count}"
                )

    # Actual and predicted class distributions.
    actual_counts = true_labels.value_counts()
    predicted_counts = pd.Series(predicted_labels).value_counts()

    # Build the terminal report.
    report_lines = [
        "=" * 65,
        "MACHINEGUARD - FROZEN MODEL EVALUATION REPORT",
        "=" * 65,
        "",
        "Evaluation dataset: CWRU Load 3",
        "Model: Frozen Random Forest",
        f"Window size: {window_size}",
        f"Features: {feature_names}",
        f"Total windows: {len(test_data)}",
        "",
        "OVERALL METRICS",
        "-" * 65,
        f"Accuracy:       {accuracy:.4f}",
        f"Macro F1:      {macro_f1:.4f}",
        f"Weighted F1:   {weighted_f1:.4f}",
        "",
        "CLASSIFICATION REPORT",
        "-" * 65,
        class_report,
        "",
        "CONFUSION MATRIX",
        "-" * 65,
        "Rows = Actual | Columns = Predicted",
        f"Class order: {CLASS_ORDER}",
        str(matrix),
        "",
        "ACTUAL VS PREDICTED COUNTS",
        "-" * 65,
    ]

    for class_name in CLASS_ORDER:
        report_lines.append(
            f"{class_name:<10} | "
            f"Actual: {int(actual_counts.get(class_name, 0)):>4} | "
            f"Predicted: {int(predicted_counts.get(class_name, 0)):>4}"
        )

    report_lines.extend(
        [
            "",
            "FAULT DETECTION SAFETY CHECK",
            "-" * 65,
            f"Fault windows predicted as Normal: {faults_called_normal}",
            "",
            "MISCLASSIFICATIONS",
            "-" * 65,
            *(errors if errors else ["No classification errors"]),
            "",
            "Note: This is a repeated inference report on Load 3.",
            "The model is frozen; no training or tuning was performed.",
            "Load 3 was excluded from model development, but has already",
            "been evaluated previously and is no longer a pristine lock-box.",
            "",
        ]
    )

    report_text = "\n".join(report_lines)

    # Print the complete report to the terminal.
    print(report_text)

    # Create report directory.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save the text report.
    report_path = REPORT_DIR / "evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    # Save the confusion matrix.
    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
    )
    matrix_df.index.name = "Actual"
    matrix_df.to_csv(REPORT_DIR / "confusion_matrix.csv")

    # Save detailed per-class metrics.
    metrics_df = pd.DataFrame(report_dict).transpose()
    metrics_df.to_csv(REPORT_DIR / "classification_metrics.csv")

    # Save individual predictions for future analysis.
    predictions_df = pd.DataFrame(
        {
            "actual": true_labels.to_numpy(),
            "predicted": predicted_labels,
        }
    )
    predictions_df.to_csv(
        REPORT_DIR / "window_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("REPORT FILES SAVED")
    print("=" * 65)
    print(f"Directory: {REPORT_DIR}")
    print(" - evaluation_report.txt")
    print(" - confusion_matrix.csv")
    print(" - classification_metrics.csv")
    print(" - window_predictions.csv")


if __name__ == "__main__":
    main()
