"""Gom cụm không giám sát cho dữ liệu HCV; nhãn chỉ dùng để tính ARI hậu kiểm."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'hcvdat0.csv'
OUT = ROOT/'results'; IMG = OUT/'hinh'


def main():
    OUT.mkdir(exist_ok=True); IMG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    y_true = df['Category'].astype(str).to_numpy()  # chỉ dành cho ARI, không đưa vào KMeans
    Xdf = df.drop(columns=['Category']).copy()
    Xdf = Xdf.drop(columns=[c for c in Xdf.columns if c.lower() in {'x', 'unnamed: 0'}], errors='ignore')
    if 'Sex' in Xdf:
        Xdf['Sex'] = Xdf['Sex'].astype(str).str.strip().str.lower().map({'f': 0.0, 'm': 1.0})
    Xdf = Xdf.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    Xdf = Xdf.dropna(axis=1, how='all')
    X = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(Xdf))

    rows=[]; models={}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        pred = km.fit_predict(X)  # tuyệt đối không dùng y_true trong fit_predict
        sil = silhouette_score(X, pred)
        ari = adjusted_rand_score(y_true, pred)
        rows.append({'n_clusters': k, 'silhouette': sil, 'ARI': ari, 'inertia': km.inertia_})
        models[k] = (km, pred)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'ket_qua_gom_cum.csv', index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(8,5)); ax.plot(result.n_clusters, result.silhouette, marker='o', label='Silhouette')
    ax.set_xlabel('Số cụm k'); ax.set_ylabel('Silhouette'); ax.set_title('Silhouette theo số cụm'); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(IMG/'silhouette_theo_k.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5)); ax.plot(result.n_clusters, result.ARI, marker='o', label='ARI')
    ax.set_xlabel('Số cụm k'); ax.set_ylabel('ARI'); ax.set_title('ARI theo số cụm (nhãn chỉ dùng đánh giá)'); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(IMG/'ari_theo_k.png', dpi=180); plt.close(fig)

    # Trực quan hóa 2D bằng PCA sklearn chỉ để vẽ; KMeans vẫn chạy trên đặc trưng chuẩn hóa đầy đủ.
    Z = PCA(n_components=2, random_state=42).fit_transform(X)
    best_k = int(result.loc[result.silhouette.idxmax(), 'n_clusters'])
    pred = models[best_k][1]
    fig, ax = plt.subplots(figsize=(8,6)); sc=ax.scatter(Z[:,0], Z[:,1], c=pred, cmap='tab10', s=24, alpha=.75)
    ax.set_title(f'KMeans minh họa trên PCA 2D (k={best_k}, chọn theo Silhouette)')
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); fig.colorbar(sc, ax=ax, label='Cụm dự đoán')
    fig.tight_layout(); fig.savefig(IMG/'kmeans_pca_2d.png', dpi=180); plt.close(fig)
    print(result.to_string(index=False)); print('k tốt nhất theo Silhouette:', best_k)
    print('Lưu ý: ARI dùng nhãn thật chỉ để đánh giá sau gom cụm; không dùng nhãn để huấn luyện KMeans.')

if __name__ == '__main__':
    main()
