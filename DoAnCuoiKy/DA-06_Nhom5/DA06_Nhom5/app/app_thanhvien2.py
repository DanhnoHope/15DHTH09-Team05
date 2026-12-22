
import os
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import joblib
import streamlit as st
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from data.tien_xu_ly import chuan_bi_du_lieu
from models.softmax import SoftmaxRegression


# ==============================
# CẤU HÌNH
# ==============================

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
DATA_PATH = os.path.join(ROOT, "data", "hcvdat0.csv")
RESULTS_DIR = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

st.set_page_config(
    page_title="DA-06 | HCV Classification",
    page_icon="🧬",
    layout="wide"
)


# ==============================
# GIAO DIỆN
# ==============================

st.title("🧬 PHÂN LOẠI GIAI ĐOẠN VIÊM GAN SIÊU VI C")
st.subheader("Đề tài DA-06")

st.markdown("""
Ứng dụng sử dụng hai mô hình học máy:
- **Softmax Regression:** Tự xây dựng bằng NumPy.
- **Logistic Regression:** Sử dụng thư viện Scikit-learn.

Mục tiêu là phân loại dữ liệu thành 5 nhóm.
""")

st.divider()


# ==============================
# ĐỌC DỮ LIỆU
# ==============================

if not os.path.exists(DATA_PATH):
    st.error("Không tìm thấy file data/hcvdat0.csv!")
    st.info("Hãy đặt file hcvdat0.csv vào thư mục data.")
    st.stop()

df = pd.read_csv(DATA_PATH)

st.header("1. Tổng quan dữ liệu")

col1, col2, col3 = st.columns(3)

col1.metric("Tổng số mẫu", len(df))
col2.metric("Số thuộc tính", len(df.columns))
col3.metric("Giá trị thiếu", int(df.isnull().sum().sum()))

with st.expander("Xem dữ liệu gốc"):
    st.dataframe(df, use_container_width=True)

st.subheader("Phân bố các nhóm phân loại")

if "Category" in df.columns:
    category_counts = df["Category"].value_counts()
    st.bar_chart(category_counts)

    st.dataframe(
        category_counts.rename("Số lượng mẫu").to_frame(),
        use_container_width=True
    )

st.subheader("2. Thống kê dữ liệu thiếu")

missing = df.isnull().sum().to_frame("Số giá trị thiếu")
missing = missing[missing["Số giá trị thiếu"] > 0]

if not missing.empty:
    st.dataframe(missing, use_container_width=True)
else:
    st.success("Không có dữ liệu thiếu.")


# ==============================
# THIẾT LẬP MÔ HÌNH
# ==============================

st.divider()
st.header("3. Huấn luyện mô hình")

col1, col2 = st.columns(2)

with col1:
    learning_rate = st.number_input(
        "Learning Rate",
        min_value=0.001,
        max_value=1.0,
        value=0.05,
        step=0.01
    )

    epochs = st.number_input(
        "Số Epochs",
        min_value=100,
        max_value=10000,
        value=3000,
        step=100
    )

with col2:
    l2 = st.number_input(
        "Hệ số điều chuẩn L2",
        min_value=0.0,
        max_value=1.0,
        value=0.01,
        step=0.01
    )

    test_size = st.slider(
        "Tỷ lệ dữ liệu kiểm tra",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        step=0.05
    )

st.caption(
    "Lưu ý: Tỷ lệ chia tập hiện được thiết lập trong module tiền xử lý. "
    "Nếu muốn thay đổi test_size tại đây, cần truyền tham số này "
    "vào hàm chuan_bi_du_lieu."
)

if st.button("🚀 BẮT ĐẦU HUẤN LUYỆN", type="primary"):

    with st.spinner("Đang tiền xử lý và huấn luyện mô hình..."):

        # Tiền xử lý
        prepared = chuan_bi_du_lieu(df)

        # Softmax Regression
        softmax = SoftmaxRegression(
            learning_rate=learning_rate,
            epochs=int(epochs),
            l2=l2,
            random_state=42,
            print_every=500
        )

        softmax.fit(
            prepared.X_train,
            prepared.y_train,
            class_weights=prepared.class_weights
        )

        y_pred_softmax = softmax.predict(prepared.X_test)

        # Logistic Regression
        sklearn_model = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42
        )

        sklearn_model.fit(
            prepared.X_train,
            prepared.y_train
        )

        y_pred_sklearn = sklearn_model.predict(
            prepared.X_test
        )

        # Đánh giá
        acc_softmax = accuracy_score(
            prepared.y_test, y_pred_softmax
        )

        f1_softmax = f1_score(
            prepared.y_test,
            y_pred_softmax,
            average="macro",
            zero_division=0
        )

        acc_sklearn = accuracy_score(
            prepared.y_test, y_pred_sklearn
        )

        f1_sklearn = f1_score(
            prepared.y_test,
            y_pred_sklearn,
            average="macro",
            zero_division=0
        )

        # Lưu mô hình
        joblib.dump(
            {
                "model": softmax,
                "imputer": prepared.imputer,
                "scaler": prepared.scaler,
                "label_encoder": prepared.label_encoder,
                "feature_names": prepared.feature_names
            },
            os.path.join(MODELS_DIR, "softmax_hcv.joblib")
        )

        joblib.dump(
            {
                "model": sklearn_model,
                "imputer": prepared.imputer,
                "scaler": prepared.scaler,
                "label_encoder": prepared.label_encoder,
                "feature_names": prepared.feature_names
            },
            os.path.join(MODELS_DIR, "logistic_sklearn_hcv.joblib")
        )

        # Lưu lịch sử Loss
        loss_df = pd.DataFrame({
            "Epoch": np.arange(
                1, len(softmax.loss_history_) + 1
            ),
            "Loss": softmax.loss_history_
        })

        loss_df.to_csv(
            os.path.join(RESULTS_DIR, "softmax_loss.csv"),
            index=False
        )

        # Lưu bảng so sánh
        comparison = pd.DataFrame({
            "Mô hình": [
                "Softmax Regression (NumPy)",
                "Logistic Regression (Scikit-learn)"
            ],
            "Accuracy": [
                acc_softmax,
                acc_sklearn
            ],
            "Macro-F1": [
                f1_softmax,
                f1_sklearn
            ]
        })

        comparison.to_csv(
            os.path.join(RESULTS_DIR, "model_comparison.csv"),
            index=False
        )

        # Lưu kết quả vào session
        st.session_state["prepared"] = prepared
        st.session_state["softmax"] = softmax
        st.session_state["sklearn_model"] = sklearn_model
        st.session_state["pred_softmax"] = y_pred_softmax
        st.session_state["pred_sklearn"] = y_pred_sklearn
        st.session_state["comparison"] = comparison

    st.success("Huấn luyện mô hình thành công!")


# ==============================
# HIỂN THỊ KẾT QUẢ
# ==============================

if "comparison" in st.session_state:

    prepared = st.session_state["prepared"]
    comparison = st.session_state["comparison"]

    y_pred_softmax = st.session_state["pred_softmax"]
    y_pred_sklearn = st.session_state["pred_sklearn"]

    st.divider()
    st.header("4. Kết quả đánh giá")

    st.subheader("Thông tin tập dữ liệu")

    c1, c2, c3 = st.columns(3)
    c1.metric("Tập huấn luyện", len(prepared.y_train))
    c2.metric("Tập kiểm tra", len(prepared.y_test))
    c3.metric("Số lớp", len(prepared.class_names))

    st.subheader("Bảng so sánh mô hình")

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.4f}",
            "Macro-F1": "{:.4f}"
        }),
        use_container_width=True
    )

    st.bar_chart(
        comparison.set_index("Mô hình")[["Accuracy", "Macro-F1"]]
    )

    # Báo cáo phân loại
    st.subheader("Báo cáo phân loại")

    model_choice = st.selectbox(
        "Chọn mô hình",
        [
            "Softmax Regression (NumPy)",
            "Logistic Regression (Scikit-learn)"
        ]
    )

    if model_choice == "Softmax Regression (NumPy)":
        predictions = y_pred_softmax
    else:
        predictions = y_pred_sklearn

    report = classification_report(
        prepared.y_test,
        predictions,
        labels=np.arange(len(prepared.class_names)),
        target_names=prepared.class_names,
        zero_division=0,
        output_dict=True
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

    # Ma trận nhầm lẫn
    st.subheader("Ma trận nhầm lẫn")

    cm = confusion_matrix(
        prepared.y_test,
        predictions,
        labels=np.arange(len(prepared.class_names))
    )

    cm_df = pd.DataFrame(
        cm,
        index=prepared.class_names,
        columns=prepared.class_names
    )

    st.dataframe(cm_df, use_container_width=True)

    # Biểu đồ Loss
    st.subheader("Biểu đồ quá trình huấn luyện")

    softmax = st.session_state["softmax"]

    loss_df = pd.DataFrame({
        "Epoch": np.arange(1, len(softmax.loss_history_) + 1),
        "Loss": softmax.loss_history_
    })

    st.line_chart(
        loss_df.set_index("Epoch")
    )

    st.success("Mô hình và kết quả đã được lưu trong thư mục models và results.")

    st.download_button(
        "⬇️ Tải bảng so sánh CSV",
        data=comparison.to_csv(index=False).encode("utf-8-sig"),
        file_name="model_comparison.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "DA-06 | Phân loại giai đoạn viêm gan siêu vi C"
)
