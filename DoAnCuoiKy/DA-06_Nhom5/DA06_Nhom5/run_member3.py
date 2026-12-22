"""
Chạy độc lập phần Thành viên 3.
Mặc định đọc CSV HCV; tự dò cột nhãn Category/target/Class.
Ví dụ:
python run_member3.py --data data/hcvdat0.csv --target Category
"""
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from models.pca import PCAFromScratch
from models.lda import LDAFromScratch

def prepare_data(path, target=None):
    df = pd.read_csv(path)
    candidates = [target] if target else ["Category", "category", "target", "Target", "Class", "class"]
    target_col = next((c for c in candidates if c and c in df.columns), None)
    if target_col is None:
        raise ValueError("Không tìm thấy cột nhãn. Hãy truyền --target TEN_COT.")
    y_raw = df[target_col].astype(str)
    # Loại các cột định danh phổ biến, không đưa vào mô hình.
    drop_cols = [target_col] + [c for c in df.columns if c.lower() in {"id", "unnamed: 0"}]
    Xdf = df.drop(columns=drop_cols).copy()

    for col in Xdf.columns:
        if Xdf[col].dtype == "object":
            values = Xdf[col].astype(str).str.strip().str.lower()
            if set(values.dropna().unique()).issubset({"m", "f", "male", "female"}):
                Xdf[col] = values.map({"m": 1, "male": 1, "f": 0, "female": 0})
            else:
                Xdf[col] = pd.to_numeric(Xdf[col], errors="coerce")
    Xdf = Xdf.apply(pd.to_numeric, errors="coerce")
    # Bỏ cột hoàn toàn không chuyển được thành số.
    Xdf = Xdf.dropna(axis=1, how="all")
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan)
    if Xdf.shape[1] == 0:
        raise ValueError("Không còn đặc trưng số sau bước chuyển đổi.")
    y = LabelEncoder().fit_transform(y_raw)
    return Xdf.to_numpy(dtype=float), y, y_raw.to_numpy(), list(Xdf.columns)

def evaluate(X_train, X_test, y_train, y_test, method, max_dim):
    rows = []
    for d in range(1, max_dim + 1):
        if method == "pca_custom":
            reducer = PCAFromScratch(n_components=d).fit(X_train)
            Ztr, Zte = reducer.transform(X_train), reducer.transform(X_test)
        elif method == "pca_sklearn":
            reducer = PCA(n_components=d, svd_solver="full").fit(X_train)
            Ztr, Zte = reducer.transform(X_train), reducer.transform(X_test)
        elif method == "lda_custom":
            reducer = LDAFromScratch(n_components=d, epsilon=1e-6).fit(X_train, y_train)
            Ztr, Zte = reducer.transform(X_train), reducer.transform(X_test)
        else:
            reducer = LinearDiscriminantAnalysis(n_components=d, solver="svd").fit(X_train, y_train)
            Ztr, Zte = reducer.transform(X_train), reducer.transform(X_test)
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
        clf.fit(Ztr, y_train)
        pred = clf.predict(Zte)
        rows.append({"method": method, "n_components": d,
                     "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)})
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/hcvdat0.csv")
    parser.add_argument("--target", default=None)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    out = Path("results"); (out/"hinh").mkdir(parents=True, exist_ok=True)
    X, y, labels_raw, feature_names = prepare_data(args.data, args.target)
    counts = pd.Series(y).value_counts()
    if counts.min() < 2:
        raise ValueError("Có lớp dưới 2 mẫu, không thể chia stratify. Kiểm tra dữ liệu.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    # Impute và chuẩn hóa chỉ fit trên tập train để tránh rò rỉ dữ liệu.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test = scaler.transform(imputer.transform(X_test))

    n_features = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    pca_max = min(12, n_features, X_train.shape[0])
    lda_max = min(4, n_classes - 1, n_features)
    results = []
    for method, limit in [("pca_custom", pca_max), ("pca_sklearn", pca_max),
                          ("lda_custom", lda_max), ("lda_sklearn", lda_max)]:
        results.extend(evaluate(X_train, X_test, y_train, y_test, method, limit))
    result_df = pd.DataFrame(results)
    result_df.to_csv(out/"ket_qua_macro_f1.csv", index=False, encoding="utf-8-sig")

    # Khảo sát epsilon của LDA tự cài đặt.
    lda_rows = []
    for eps in [0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1]:
        model = LDAFromScratch(n_components=lda_max, epsilon=eps).fit(X_train, y_train)
        Ztr, Zte = model.transform(X_train), model.transform(X_test)
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
        clf.fit(Ztr, y_train)
        score = f1_score(y_test, clf.predict(Zte), average="macro", zero_division=0)
        lda_rows.append({"epsilon": eps, "condition_number_SW": model.condition_number_,
                         "macro_f1": score})
    pd.DataFrame(lda_rows).to_csv(out/"khao_sat_epsilon.csv", index=False, encoding="utf-8-sig")

    # In số điều kiện và xử lý trường hợp suy biến bằng ridge.
    lda_diag = LDAFromScratch(n_components=lda_max, epsilon=1e-6).fit(X_train, y_train)
    print("Số mẫu train/test:", len(y_train), len(y_test))
    print("Số lớp:", n_classes, "| Số đặc trưng:", n_features)
    print("Số điều kiện cond(S_W):", lda_diag.condition_number_)
    print("LDA tối đa", lda_max, "chiều (C-1).")
    print("\nMacro-F1 theo số chiều:")
    print(result_df.to_string(index=False))
    print("\nKhảo sát epsilon:")
    print(pd.DataFrame(lda_rows).to_string(index=False))

    # Hình chiếu 2D PCA/LDA trên toàn bộ tập sau tiền xử lý train-fitted.
    # Dùng tập test để minh họa khách quan, chỉ transform.
    for name, reducer in [
        ("pca_2d", PCAFromScratch(n_components=min(2, pca_max)).fit(X_train)),
        ("lda_2d", LDAFromScratch(n_components=min(2, lda_max), epsilon=1e-6).fit(X_train, y_train))
    ]:
        Z = reducer.transform(X_test)
        if Z.shape[1] == 1:
            Z = np.column_stack([Z[:, 0], np.zeros(len(Z))])
        plt.figure(figsize=(8, 6))
        for cls in np.unique(y_test):
            mask = y_test == cls
            plt.scatter(Z[mask, 0], Z[mask, 1], label=f"Lớp {cls}", alpha=0.75)
        plt.xlabel("Thành phần 1"); plt.ylabel("Thành phần 2")
        plt.title(f"Hình chiếu {name.upper()} trên tập kiểm tra")
        plt.legend(); plt.tight_layout()
        plt.savefig(out/"hinh"/f"{name}.png", dpi=180); plt.close()

    plt.figure(figsize=(8, 5))
    for method in result_df["method"].unique():
        part = result_df[result_df.method == method]
        plt.plot(part.n_components, part.macro_f1, marker="o", label=method)
    plt.xlabel("Số chiều"); plt.ylabel("Macro-F1")
    plt.title("Macro-F1 theo số chiều PCA và LDA")
    plt.legend(); plt.grid(alpha=0.25); plt.tight_layout()
    plt.savefig(out/"hinh"/"macro_f1_theo_so_chieu.png", dpi=180); plt.close()
    print("\nĐã lưu bảng và hình trong thư mục results/.")

if __name__ == "__main__":
    main()
