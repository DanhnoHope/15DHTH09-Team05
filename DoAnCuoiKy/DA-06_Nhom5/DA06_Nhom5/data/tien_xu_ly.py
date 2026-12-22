"""Tiền xử lý dữ liệu HCV: thống kê thiếu, chia tập, mã hóa và chuẩn hóa."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


TARGET = "Category"
DROP_COLUMNS = ["Unnamed: 0"]


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    class_names: np.ndarray
    feature_names: list
    class_weights: np.ndarray
    scaler: StandardScaler
    imputer: SimpleImputer
    label_encoder: LabelEncoder


def thong_ke_du_lieu(df: pd.DataFrame) -> None:
    """In tổng quan và số mẫu có dữ liệu thiếu theo từng lớp trước xử lý."""
    print("\n========== THÔNG TIN DỮ LIỆU ==========")
    print(f"Kích thước: {df.shape[0]} dòng x {df.shape[1]} cột")
    print(f"Tổng số ô bị thiếu: {int(df.isna().sum().sum())}")

    feature_cols = [
        c for c in df.columns
        if c not in [TARGET] + DROP_COLUMNS
    ]
    missing_rows = df[feature_cols].isna().sum(axis=1)
    report = (
        pd.DataFrame({"Category": df[TARGET], "So_o_thieu": missing_rows})
        .groupby("Category")
        .agg(
            So_mau=("So_o_thieu", "size"),
            So_mau_co_thieu=("So_o_thieu", lambda s: int((s > 0).sum())),
            Tong_o_thieu=("So_o_thieu", "sum"),
        )
    )
    print("\nThống kê dữ liệu thiếu theo lớp (trước xử lý):")
    print(report.to_string())
    print("\nSố lượng mẫu mỗi lớp:")
    print(df[TARGET].value_counts().to_string())


def chuan_bi_du_lieu(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    """Chia stratified trước, sau đó chỉ fit imputer/scaler trên tập train."""
    if TARGET not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhãn '{TARGET}'.")

    data = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()
    data = data.dropna(subset=[TARGET])

    y_text = data[TARGET].astype(str)
    X_df = data.drop(columns=[TARGET]).copy()

    # Mã hóa giới tính theo quy ước nhất quán: f=0, m=1.
    if "Sex" in X_df.columns:
        sex = X_df["Sex"].astype(str).str.strip().str.lower()
        X_df["Sex"] = sex.map({"f": 0.0, "m": 1.0})
        if X_df["Sex"].isna().any():
            raise ValueError("Cột Sex có giá trị ngoài 'f'/'m'; cần kiểm tra dữ liệu.")

    # Chuyển các đặc trưng về kiểu số.
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")

    feature_names = X_df.columns.tolist()
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)

    # Chia trước khi học median và mean/std để tránh rò rỉ dữ liệu kiểm tra.
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_df)
    X_test_imp = imputer.transform(X_test_df)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imp)
    X_test = scaler.transform(X_test_imp)

    # Trọng số nghịch đảo tần suất lớp, tính từ tập huấn luyện.
    counts = np.bincount(y_train, minlength=len(label_encoder.classes_))
    n_classes = len(counts)
    n_train = len(y_train)
    class_weights = n_train / (n_classes * counts)

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train, dtype=int),
        y_test=np.asarray(y_test, dtype=int),
        class_names=label_encoder.classes_,
        feature_names=feature_names,
        class_weights=class_weights,
        scaler=scaler,
        imputer=imputer,
        label_encoder=label_encoder,
    )
