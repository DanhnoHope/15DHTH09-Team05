"""Chương trình chính - DA-06 HCV, phần Người 2."""

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from data.tien_xu_ly import thong_ke_du_lieu, chuan_bi_du_lieu
from models.softmax import SoftmaxRegression


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "hcvdat0.csv")
RESULTS_DIR = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "models")


def danh_gia(ten, y_true, y_pred, class_names):
    print(f"\n========== {ten} ==========")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro-F1 : {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, labels=np.arange(len(class_names)),
        target_names=class_names, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print("Không tìm thấy data/hcvdat0.csv.")
        print("Hãy đặt file CSV vào thư mục data của dự án.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    thong_ke_du_lieu(df)

    prepared = chuan_bi_du_lieu(df)

    print("\n========== CHIA TẬP DỮ LIỆU ==========")
    print(f"Train: {prepared.X_train.shape[0]} mẫu")
    print(f"Test : {prepared.X_test.shape[0]} mẫu")
    print("Các lớp:", list(prepared.class_names))
    print("Trọng số lớp:", np.round(prepared.class_weights, 4))

    # Mô hình Softmax Regression tự cài đặt bằng NumPy.
    softmax = SoftmaxRegression(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        random_state=42,
        print_every=500,
    )
    softmax.fit(
        prepared.X_train,
        prepared.y_train,
        class_weights=prepared.class_weights,
    )
    y_pred_softmax = softmax.predict(prepared.X_test)
    danh_gia("SOFTMAX REGRESSION (NUMPY)", prepared.y_test,
             y_pred_softmax, prepared.class_names)

    # Mô hình Scikit-learn dùng để đối chiếu.
    sklearn_model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )
    sklearn_model.fit(prepared.X_train, prepared.y_train)
    y_pred_sklearn = sklearn_model.predict(prepared.X_test)
    danh_gia("LOGISTIC REGRESSION (SCIKIT-LEARN)", prepared.y_test,
             y_pred_sklearn, prepared.class_names)

    # Lưu mô hình và thông tin tiền xử lý để có thể sử dụng lại.
    joblib.dump(
        {
            "model": softmax,
            "imputer": prepared.imputer,
            "scaler": prepared.scaler,
            "label_encoder": prepared.label_encoder,
            "feature_names": prepared.feature_names,
        },
        os.path.join(MODELS_DIR, "softmax_hcv.joblib"),
    )
    joblib.dump(
        {
            "model": sklearn_model,
            "imputer": prepared.imputer,
            "scaler": prepared.scaler,
            "label_encoder": prepared.label_encoder,
            "feature_names": prepared.feature_names,
        },
        os.path.join(MODELS_DIR, "logistic_sklearn_hcv.joblib"),
    )

    # Lưu lịch sử loss và bảng so sánh metric.
    pd.DataFrame({
        "epoch": np.arange(1, len(softmax.loss_history_) + 1),
        "loss": softmax.loss_history_,
    }).to_csv(os.path.join(RESULTS_DIR, "softmax_loss.csv"), index=False)

    comparison = pd.DataFrame([
        {
            "Model": "Softmax Regression (NumPy)",
            "Accuracy": accuracy_score(prepared.y_test, y_pred_softmax),
            "Macro_F1": f1_score(prepared.y_test, y_pred_softmax,
                                 average="macro", zero_division=0),
        },
        {
            "Model": "Logistic Regression (Scikit-learn)",
            "Accuracy": accuracy_score(prepared.y_test, y_pred_sklearn),
            "Macro_F1": f1_score(prepared.y_test, y_pred_sklearn,
                                 average="macro", zero_division=0),
        },
    ])
    comparison.to_csv(
        os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False
    )
    comparison.to_json(
        os.path.join(RESULTS_DIR, "model_comparison.json"),
        orient="records", force_ascii=False, indent=2
    )

    print("\n========== SO SÁNH MÔ HÌNH ==========")
    print(comparison.to_string(index=False))
    print("\nĐã lưu mô hình trong thư mục models/ và kết quả trong results/.")


if __name__ == "__main__":
    main()
