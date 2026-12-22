"""
LDA Fisher đa lớp tự cài đặt bằng NumPy.
Tính S_W, S_B và giải bài toán trị riêng với điều chuẩn S_W + epsilon*I.
"""
import numpy as np

class LDAFromScratch:
    def __init__(self, n_components=None, epsilon=1e-6):
        self.n_components = n_components
        self.epsilon = float(epsilon)
        self.mean_ = None
        self.classes_ = None
        self.S_W_ = None
        self.S_B_ = None
        self.regularized_matrix_ = None
        self.components_ = None
        self.eigenvalues_ = None
        self.condition_number_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X phải là ma trận 2 chiều và có số dòng bằng y.")
        if not np.isfinite(X).all():
            raise ValueError("X còn NaN hoặc vô cực. Hãy tiền xử lý trước LDA.")
        classes = np.unique(y)
        n, p = X.shape
        c = len(classes)
        max_components = min(c - 1, p)
        k = max_components if self.n_components is None else int(self.n_components)
        if c < 2:
            raise ValueError("LDA cần ít nhất 2 lớp.")
        if not 1 <= k <= max_components:
            raise ValueError(f"LDA tối đa {max_components} chiều với dữ liệu này.")
        if self.epsilon < 0:
            raise ValueError("epsilon phải không âm.")

        self.mean_ = X.mean(axis=0)
        self.classes_ = classes
        self.n_features_in_ = p
        Sw = np.zeros((p, p), dtype=float)
        Sb = np.zeros((p, p), dtype=float)

        for cls in classes:
            Xc = X[y == cls]
            mean_c = Xc.mean(axis=0)
            centered = Xc - mean_c
            Sw += centered.T @ centered
            diff = (mean_c - self.mean_).reshape(-1, 1)
            Sb += Xc.shape[0] * (diff @ diff.T)

        self.S_W_ = (Sw + Sw.T) / 2
        self.S_B_ = (Sb + Sb.T) / 2
        # Số điều kiện trước điều chuẩn: inf thể hiện ma trận suy biến/gần suy biến.
        self.condition_number_ = float(np.linalg.cond(self.S_W_))
        scale = float(np.trace(self.S_W_) / p) if p else 1.0
        ridge = self.epsilon * (scale if scale > 0 else 1.0)
        A = self.S_W_ + ridge * np.eye(p)
        self.regularized_matrix_ = A

        # Whitening ổn định hơn việc gọi inv(Sw) trực tiếp.
        vals, vecs = np.linalg.eigh((A + A.T) / 2)
        floor = max(np.max(np.abs(vals)) * 1e-12, 1e-12)
        vals = np.maximum(vals, floor)
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        M = inv_sqrt @ self.S_B_ @ inv_sqrt
        eigvals, eigvecs = np.linalg.eigh((M + M.T) / 2)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        directions = inv_sqrt @ eigvecs[:, order]
        self.components_ = directions[:, :k].T
        self.eigenvalues_ = eigvals[:k]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.components_ is None:
            raise RuntimeError("Hãy gọi fit trước transform.")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng đầu vào không khớp dữ liệu huấn luyện.")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
