"""
PCA tự cài đặt bằng NumPy thông qua phân rã SVD.
Không dùng sklearn để tính phép chiếu PCA trong lớp này.
"""
import numpy as np

class PCAFromScratch:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_features_in_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("X phải là ma trận 2 chiều và có ít nhất 2 mẫu.")
        if not np.isfinite(X).all():
            raise ValueError("X còn NaN hoặc vô cực. Hãy tiền xử lý trước khi PCA.")
        n, p = X.shape
        k = min(n, p) if self.n_components is None else int(self.n_components)
        if not 1 <= k <= min(n, p):
            raise ValueError(f"n_components phải nằm trong [1, {min(n, p)}].")

        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_
        # SVD: X_centered = U @ diag(s) @ Vt
        _, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)
        self.components_ = Vt[:k]
        variances = (singular_values ** 2) / (n - 1)
        total = variances.sum()
        self.explained_variance_ = variances[:k]
        self.explained_variance_ratio_ = (
            variances[:k] / total if total > 0 else np.zeros(k)
        )
        self.n_features_in_ = p
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.components_ is None:
            raise RuntimeError("Hãy gọi fit trước transform.")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng đầu vào không khớp dữ liệu huấn luyện.")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        if self.components_ is None:
            raise RuntimeError("Hãy gọi fit trước inverse_transform.")
        Z = np.asarray(Z, dtype=float)
        return Z @ self.components_ + self.mean_
