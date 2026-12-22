"""Thực nghiệm đánh giá và khảo sát số mẫu lớp hiếm cho DA-06.

- Dùng cùng một phép chia stratified 80/20, random_state=42.
- Imputer/scaler chỉ fit trên train để tránh rò rỉ dữ liệu.
- Thử tăng số mẫu lớp Suspect trong TRAIN lên 7, 10, 15, 20, 30 bằng
  bootstrap (lấy mẫu có hoàn lại); tập test giữ nguyên.
- So sánh PCA (12 chiều tối đa) và LDA (4 chiều tối đa), cùng LogisticRegression.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.pca import PCAFromScratch
from models.lda import LDAFromScratch

DATA = ROOT / 'data' / 'hcvdat0.csv'
OUT = ROOT / 'results'
IMG = OUT / 'hinh'


def load_split():
    df = pd.read_csv(DATA)
    y_text = df['Category'].astype(str)
    Xdf = df.drop(columns=['Category']).copy()
    # X là số thứ tự mẫu, không phải đặc trưng dự báo.
    Xdf = Xdf.drop(columns=[c for c in Xdf.columns if c.lower() in {'x', 'unnamed: 0'}], errors='ignore')
    if 'Sex' in Xdf:
        Xdf['Sex'] = Xdf['Sex'].astype(str).str.strip().str.lower().map({'f': 0.0, 'm': 1.0})
    Xdf = Xdf.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    Xdf = Xdf.dropna(axis=1, how='all')
    le = LabelEncoder()
    y = le.fit_transform(y_text)
    Xtr_df, Xte_df, ytr, yte = train_test_split(
        Xdf, y, test_size=0.2, random_state=42, stratify=y)
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(imputer.fit_transform(Xtr_df))
    Xte = scaler.transform(imputer.transform(Xte_df))
    return Xtr, Xte, np.asarray(ytr), np.asarray(yte), le, Xdf.columns.tolist()


def bootstrap_rare_class(X, y, target_count, rare_label):
    """Chỉ lấy mẫu bổ sung trong tập train; không thay đổi tập test."""
    rng = np.random.default_rng(42)
    idx = np.flatnonzero(y == rare_label)
    if len(idx) >= target_count:
        return X.copy(), y.copy()
    extra = rng.choice(idx, size=target_count-len(idx), replace=True)
    return np.vstack([X, X[extra]]), np.concatenate([y, y[extra]])


def fit_predict(method, Xtr, ytr, Xte):
    if method == 'PCA':
        k = min(12, Xtr.shape[1], Xtr.shape[0])
        reducer = PCAFromScratch(n_components=k).fit(Xtr)
        Ztr, Zte = reducer.transform(Xtr), reducer.transform(Xte)
        dims = k
    else:
        k = min(4, len(np.unique(ytr))-1, Xtr.shape[1])
        reducer = LDAFromScratch(n_components=k, epsilon=1e-6).fit(Xtr, ytr)
        Ztr, Zte = reducer.transform(Xtr), reducer.transform(Xte)
        dims = k
    clf = LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)
    clf.fit(Ztr, ytr)
    return clf.predict(Zte), dims


def main():
    OUT.mkdir(exist_ok=True); IMG.mkdir(parents=True, exist_ok=True)
    Xtr, Xte, ytr, yte, le, features = load_split()
    classes = np.arange(len(le.classes_))
    names = list(le.classes_)
    rare_label = int(np.where(le.classes_ == '0s=suspect Blood Donor')[0][0])
    print('Train/test:', len(ytr), len(yte), '| classes:', names)
    print('Train distribution before resampling:', dict(zip(*np.unique(ytr, return_counts=True))))

    # Đánh giá chuẩn PCA/LDA trên tập train gốc.
    base_rows = []
    for method in ['PCA', 'LDA']:
        pred, dims = fit_predict(method, Xtr, ytr, Xte)
        base_rows.append({'method': method, 'n_components': dims,
                          'accuracy': accuracy_score(yte, pred),
                          'macro_f1': f1_score(yte, pred, average='macro', zero_division=0)})
        cm = confusion_matrix(yte, pred, labels=classes)
        pd.DataFrame(cm, index=names, columns=names).to_csv(
            OUT/f'confusion_matrix_{method.lower()}.csv', encoding='utf-8-sig')
        report = classification_report(yte, pred, labels=classes, target_names=names,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).transpose().to_csv(
            OUT/f'classification_report_{method.lower()}.csv', encoding='utf-8-sig')
        disp = ConfusionMatrixDisplay(cm, display_labels=names)
        fig, ax = plt.subplots(figsize=(10, 8)); disp.plot(ax=ax, xticks_rotation=45, cmap='Blues', colorbar=False)
        ax.set_title(f'Ma trận nhầm lẫn – {method}'); fig.tight_layout()
        fig.savefig(IMG/f'confusion_matrix_{method.lower()}.png', dpi=180); plt.close(fig)

    pd.DataFrame(base_rows).to_csv(OUT/'so_sanh_pca_lda.csv', index=False, encoding='utf-8-sig')

    # Thí nghiệm số mẫu lớp hiếm: 7,10,15,20,30.
    rows = []
    for target_n in [7, 10, 15, 20, 30]:
        X_aug, y_aug = bootstrap_rare_class(Xtr, ytr, target_n, rare_label)
        actual_n = int(np.sum(y_aug == rare_label))
        for method in ['PCA', 'LDA']:
            pred, dims = fit_predict(method, X_aug, y_aug, Xte)
            rows.append({'target_rare_samples': target_n, 'actual_train_rare_samples': actual_n,
                         'method': method, 'n_components': dims,
                         'accuracy': accuracy_score(yte, pred),
                         'macro_f1': f1_score(yte, pred, average='macro', zero_division=0),
                         'resampling': 'bootstrap_with_replacement' if target_n > int(np.sum(ytr == rare_label)) else 'none'})
    exp = pd.DataFrame(rows)
    exp.to_csv(OUT/'thi_nghiem_lop_hiếm.csv', index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in ['PCA', 'LDA']:
        part = exp[exp.method == method]
        ax.plot(part.target_rare_samples, part.macro_f1, marker='o', label=method)
    ax.set_xlabel('Số mẫu lớp Suspect trong tập train'); ax.set_ylabel('Macro-F1 trên tập test cố định')
    ax.set_title('Ảnh hưởng của số mẫu lớp hiếm đến Macro-F1'); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(IMG/'macro_f1_lop_hiếm.png', dpi=180); plt.close(fig)

    print('\nSo sánh PCA/LDA:'); print(pd.DataFrame(base_rows).to_string(index=False))
    print('\nThí nghiệm lớp hiếm:'); print(exp.to_string(index=False))
    print('\nĐã lưu kết quả tại', OUT)

if __name__ == '__main__':
    main()
