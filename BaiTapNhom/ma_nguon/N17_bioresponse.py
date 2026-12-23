# -*- coding: utf-8 -*-
"""
BÀI TẬP NHÓM - LỚP 15DHTH09 - HK1 2026-2027
Nhóm 05 - Mã đề tài N17: Dự đoán phản ứng sinh học của phân tử từ tính chất hoá học
Bộ dữ liệu: Bioresponse (OpenML, phiên bản 1) - 3.751 phân tử x 1.776 mô tả tử hoá học.

Cách chạy:
    pip install -r requirements.txt
    python N17_bioresponse.py

Mã tự tải dữ liệu Bioresponse từ OpenML ở lần chạy đầu (máy cần Internet).
Mọi kết quả ghi vào thư mục ketqua/: bảng CSV, hình PNG và so_lieu.json.
Hạt giống ngẫu nhiên cố định: RANDOM_STATE = 62.
"""

import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,
                             davies_bouldin_score, f1_score, roc_auc_score,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

RANDOM_STATE = 62
OUT = "ketqua_n17"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})
S = {}          # so_lieu.json: mọi con số mà báo cáo trích ra


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("  -> hình", name)


def save_table(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")
    print("  -> bảng", name)


# =====================================================================
# PHẦN A. THU THẬP VÀ TRỰC QUAN HOÁ DỮ LIỆU (4 điểm)
# =====================================================================
print("== PHẦN A: thu thập và trực quan hoá dữ liệu ==")

t0 = time.time()
ds = fetch_openml("Bioresponse", version=1, as_frame=True, parser="auto")
X = ds.data.copy()
y = ds.target.astype(int)
S["tai_du_lieu_giay"] = round(time.time() - t0, 1)
S["kich_thuoc"] = list(X.shape)
S["so_cot_nhan"] = int(y.shape[0])
S["nhan_1"] = int((y == 1).sum())
S["nhan_0"] = int((y == 0).sum())
S["nhan_1_pct"] = round(100 * (y == 1).mean(), 2)
S["nhan_0_pct"] = round(100 * (y == 0).mean(), 2)
S["de_bai_kich_thuoc"] = [3751, 1776]
S["de_bai_so_lop"] = 2
print(f"  kích thước {X.shape}, lớp 1 = {S['nhan_1']}, lớp 0 = {S['nhan_0']}")

# --- Bảng kiểm kê: kiểu, số giá trị khác nhau, ô khuyết, thống kê mô tả ---
so_gia_tri_khac = X.nunique()
missing = X.isna().sum()
S["tong_o_khuyet"] = int(missing.sum())
S["so_cot_khuyet"] = int((missing > 0).sum())
S["so_cot_hang_muc"] = 0                  # toàn bộ 1.776 cột đều là số thực, không có cột chữ
S["so_ban_ghi_trung"] = int(X.duplicated().sum())
S["so_ban_ghi_dung_lai"] = int(len(X) - S["so_ban_ghi_trung"])
S["kieu_du_lieu"] = X.dtypes.astype(str).value_counts().to_dict()
print(f"  ô khuyết {S['tong_o_khuyet']}, bản ghi trùng {S['so_ban_ghi_trung']}")

desc = X.describe().T                     # count, mean, std, min, 25,50,75, max
desc["khac_biet"] = so_gia_tri_khac
desc["khuyet"] = missing
save_table(desc.reset_index().rename(columns={"index": "cot"}), "A_bang_kiem_ke.csv")

# Tóm tắt toàn bộ 1.776 cột thành vài dòng cho báo cáo
S["so_cot_hang"] = int((so_gia_tri_khac == 1).sum())          # cột chỉ có một giá trị
S["so_cot_nhi_phan"] = int((so_gia_tri_khac == 2).sum())       # cột chỉ nhận 0 và 1
S["so_cot_bien_thien"] = int((desc["std"] > 0).sum())
S["desc"] = {
    "mean_min": round(float(desc["mean"].min()), 4), "mean_max": round(float(desc["mean"].max()), 4),
    "mean_tb": round(float(desc["mean"].mean()), 4),
    "std_min": round(float(desc["std"].min()), 4), "std_max": round(float(desc["std"].max()), 4),
    "std_tb": round(float(desc["std"].mean()), 4),
    "min_all": round(float(desc["min"].min()), 4), "max_all": round(float(desc["max"].max()), 4),
    "khac_biet_min": int(so_gia_tri_khac.min()), "khac_biet_max": int(so_gia_tri_khac.max()),
    "khac_biet_tb": int(round(so_gia_tri_khac.mean())),
    "so_cot_hang": S["so_cot_hang"],
    "so_cot_nhi_phan": S["so_cot_nhi_phan"],
}
# bảng mô tả 10 đặc trưng đầu để đưa vào báo cáo
mau_cot = list(X.columns[:10])
S["desc_10cot"] = [[c, round(float(desc.loc[c, "mean"]), 3), round(float(desc.loc[c, "std"]), 3),
                    round(float(desc.loc[c, "min"]), 3), round(float(desc.loc[c, "max"]), 3),
                    int(desc.loc[c, "khac_biet"])] for c in mau_cot]

# --- Hình A1: tỉ lệ hai lớp ---
fig, ax = plt.subplots(figsize=(4.2, 3.0))
bars = ax.bar(["Không phản ứng (0)", "Có phản ứng (1)"], [S["nhan_0"], S["nhan_1"]],
              color=["#7f8fa6", "#c0392b"])
for b, v in zip(bars, [S["nhan_0"], S["nhan_1"]]):
    ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v} ({100*v/len(y):.1f}%)", ha="center", fontsize=8)
ax.set_ylabel("Số phân tử")
ax.set_xlabel("Nhãn lớp")
ax.set_title("Tỉ lệ hai lớp của bộ Bioresponse")
ax.set_ylim(0, 2350)
save(fig, "A1_ti_le_lop.png")

# --- Hình A2: histogram toàn bộ giá trị descriptor ---
fig, ax = plt.subplots(figsize=(5.0, 3.0))
vals = X.values.ravel()
ax.hist(vals, bins=120, color="#2c6e91")
ax.set_xlabel("Giá trị mô tả tử hoá học (đã chuẩn hoá)")
ax.set_ylabel("Số ô dữ liệu")
ax.set_title("Phân bố toàn bộ 6,66 triệu giá trị descriptor")
save(fig, "A2_histogram_mo_ta.png")
S["gia_tri_nho_nhat"] = round(float(vals.min()), 3)
S["gia_tri_lon_nhat"] = round(float(vals.max()), 3)
S["gia_tri_tb"] = round(float(vals.mean()), 4)
S["so_o_du_lieu"] = int(vals.size)

# --- Chọn đặc trưng theo tương quan điểm - nhị phân (chỉ để vẽ, dùng cả dữ liệu) ---
corr_nhan = X.apply(lambda c: np.corrcoef(c, y)[0, 1])
corr_nhan = corr_nhan.dropna()
top_feat = corr_nhan.abs().sort_values(ascending=False).head(20).index.tolist()
f1, f2 = top_feat[0], top_feat[1]
S["scatter_feat"] = [f1, f2, round(float(corr_nhan[f1]), 4), round(float(corr_nhan[f2]), 4)]

# --- Hình A3: histogram/boxplot 8 đặc trưng mạnh nhất theo lớp ---
fig, axes = plt.subplots(2, 4, figsize=(9.5, 4.6))
for k, c in enumerate(top_feat[:8]):
    ax = axes.ravel()[k]
    ax.boxplot([X.loc[y == 0, c], X.loc[y == 1, c]], tick_labels=["0", "1"])
    ax.set_title(c, fontsize=8)
    ax.set_xlabel("Nhãn lớp")
    if k % 4 == 0:
        ax.set_ylabel("Giá trị")
fig.suptitle("Boxplot 8 đặc trưng tương quan mạnh nhất với nhãn", fontsize=9)
save(fig, "A3_boxplot_top8.png")

# --- Hình A4 (bắt buộc): phân tán 2D hai đặc trưng tách lớp tốt nhất ---
fig, ax = plt.subplots(figsize=(5.4, 4.0))
for lab, color, name in [(0, "#7f8fa6", "Không phản ứng"), (1, "#c0392b", "Có phản ứng")]:
    m = y == lab
    ax.scatter(X.loc[m, f1], X.loc[m, f2], s=9, alpha=0.45, c=color, label=name, linewidths=0)
ax.set_xlabel(f"{f1} (r = {corr_nhan[f1]:.3f} với nhãn)")
ax.set_ylabel(f"{f2} (r = {corr_nhan[f2]:.3f} với nhãn)")
ax.set_title("Phân tán 2D hai đặc trưng phân biệt lớp tốt nhất")
ax.legend(markerscale=2, fontsize=8)
save(fig, "A4_phan_tan_2d.png")

# --- Hình A5: ECDF độ lệch chuẩn từng cột (biểu đồ bậc thang) ---
fig, ax = plt.subplots(figsize=(5.0, 3.0))
std_sorted = np.sort(desc.loc[desc["std"] > 0, "std"].values)   # bỏ cột hằng (độ lệch chuẩn = 0)
ax.step(std_sorted, np.arange(1, len(std_sorted) + 1) / len(std_sorted), where="post", color="#1e7b4f")
ax.set_xlabel("Độ lệch chuẩn của một cột")
ax.set_ylabel("Tỉ lệ cột có độ lệch chuẩn ≤ x")
ax.set_title(f"Hàm phân bố tích luỹ độ lệch chuẩn của {len(std_sorted)} cột có biến thiên")
save(fig, "A5_ecdf_std.png")

# --- Hình A6 + A7: tương quan 20 đặc trưng mạnh nhất, và top 10 |r| với nhãn ---
fig, ax = plt.subplots(figsize=(6.2, 5.2))
cm = np.corrcoef(X[top_feat].values.T)
im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(20)); ax.set_xticklabels(top_feat, rotation=90, fontsize=6)
ax.set_yticks(range(20)); ax.set_yticklabels(top_feat, fontsize=6)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="Hệ số tương quan Pearson")
ax.set_title("Ma trận tương quan 20 đặc trưng mạnh nhất")
save(fig, "A6_heatmap_tuong_quan.png")

fig, ax = plt.subplots(figsize=(5.0, 3.4))
t10 = corr_nhan.abs().sort_values(ascending=False).head(10)[::-1]
ax.barh(t10.index, t10.values, color="#8e44ad")
ax.set_xlabel("|r| với nhãn lớp")
ax.set_ylabel("Đặc trưng")
ax.set_title("Mười đặc trưng tương quan mạnh nhất với nhãn")
save(fig, "A7_top10_tuong_quan.png")

# --- Bảng B0 dùng lại: tương quan các cặp > 0,9 (tính ở phần B nhưng cần sớm) ---
print("  tính ma trận tương quan 1.776 x 1.776 ...")
t_corr = time.time()
C = np.corrcoef(X.values.T)
S["thoi_gian_tuong_quan"] = round(time.time() - t_corr, 1)
iu = np.triu_indices_from(C, k=1)
pairs = C[iu]
S["so_cap_tren_0_9"] = int((np.abs(pairs) > 0.9).sum())
S["so_cap_tren_0_8"] = int((np.abs(pairs) > 0.8).sum())
S["so_cap_tong"] = int(pairs.size)
idx = np.argsort(-np.abs(pairs))[:5]
S["cap_manh_nhat"] = [[X.columns[iu[0][i]], X.columns[iu[1][i]], round(float(pairs[i]), 4)] for i in idx]
S["tuong_quan_nhan_manh_nhat"] = [f1, round(float(corr_nhan[f1]), 4)]

save_table(pd.DataFrame({"cot_A": [X.columns[iu[0][i]] for i in np.where(np.abs(pairs) > 0.9)[0]],
                         "cot_B": [X.columns[iu[1][i]] for i in np.where(np.abs(pairs) > 0.9)[0]],
                         "r": [round(float(pairs[i]), 4) for i in np.where(np.abs(pairs) > 0.9)[0]]}),
           "B_cap_tuong_quan_tren_0_9.csv")

# =====================================================================
# PHẦN B. TIỀN XỬ LÝ, TƯƠNG QUAN, CHỌN THUẬT TOÁN (3 điểm)
# =====================================================================
print("== PHẦN B: tiền xử lý và chọn thuật toán ==")

# --- Ngoại lai: đếm ô có |z| > 3 (dữ liệu đã chuẩn hoá sẵn nhưng vẫn lệch) ---
z = (X - X.mean()) / X.std()
S["o_ngoai_z3"] = int((z.abs() > 3).sum().sum())
S["o_ngoai_z3_pct"] = round(100 * S["o_ngoai_z3"] / vals.size, 3)
S["cot_co_ngoai_la"] = int((z.abs() > 3).any().sum())
S["ban_ghi_co_ngoai_la"] = int((z.abs() > 3).any(axis=1).sum())
S["o_ngoai_z5"] = int((z.abs() > 5).sum().sum())
S["ty_le_giu_lai"] = 100.0
print(f"  ô ngoại lai |z|>3: {S['o_ngoai_z3']} ({S['o_ngoai_z3_pct']}%)")

# Không xoá bản ghi nào: mỗi phân tử là một quan sát không thể thay thế,
# ngoại lai ở đây là giá trị descriptor thật của phân tử, không phải lỗi nhập.
# Mô hình cây không bị ảnh hưởng; mô hình tuyến tính dùng StandardScaler.
S["xu_ly_khuyet"] = "Không có ô khuyết nên không phải điền."
S["xu_ly_ngoai_la"] = "Giữ toàn bộ 3.751 bản ghi, không xoá dòng nào."
S["xu_ly_hang_muc"] = "Không có cột hạng mục, toàn bộ 1.776 cột là số thực."

Xtr_all, Xte_hold, ytr_all, yte_hold = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
S["holdout"] = [int(len(Xtr_all)), int(len(Xte_hold))]

# --- 4 thuật toán khác họ, kiểm định chéo phân tầng 5 phần ---
models = {
    "Hồi quy logistic": ("tuyến tính", make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))),
    "SVM nhân RBF": ("máy vector hỗ trợ", make_pipeline(
        StandardScaler(), SVC(C=1.0, random_state=RANDOM_STATE))),
    "Rừng ngẫu nhiên": ("bagging cây", RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
    "Tăng cường gradient": ("boosting cây", HistGradientBoostingClassifier(
        random_state=RANDOM_STATE)),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
Xv = X.values
yv = y.values

ket_qua_cv = []
print("  kiểm định chéo 5 phần cho 4 thuật toán ...")
for ten, (ho, mdl) in models.items():
    accs, f1s, aucs, times = [], [], [], []
    for k, (itr, ite) in enumerate(skf.split(Xv, yv), 1):
        Xa, Xb = X.iloc[itr], X.iloc[ite]
        ya, yb = yv[itr], yv[ite]
        t = time.time()
        mdl.fit(Xa, ya)
        times.append(time.time() - t)
        accs.append(mdl.score(Xb, yb))
        if hasattr(mdl, "decision_function"):
            sc = mdl.decision_function(Xb)
        else:
            sc = mdl.predict_proba(Xb)[:, 1]
        aucs.append(roc_auc_score(yb, sc))
        f1s.append(f1_score(yb, mdl.predict(Xb)))
        print(f"    {ten} phần {k}: acc {accs[-1]:.4f} ({times[-1]:.1f}s)")
    row = {"thuat_toan": ten, "ho": ho,
           "acc_tb": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4),
           "f1_tb": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s)), 4),
           "auc_tb": round(float(np.mean(aucs)), 4), "auc_sd": round(float(np.std(aucs)), 4),
           "giay_moi_phan": round(float(np.mean(times)), 2),
           "giay_tong": round(float(np.sum(times)), 1)}
    ket_qua_cv.append(row)
save_table(pd.DataFrame(ket_qua_cv), "B_kiem_dinh_cheo.csv")
S["cv"] = ket_qua_cv
best = max(ket_qua_cv, key=lambda r: r["acc_tb"])
S["mo_hinh_tot_nhat"] = best["thuat_toan"]

# --- Hình B1: so sánh độ chính xác kèm độ lệch chuẩn ---
fig, ax = plt.subplots(figsize=(5.6, 3.2))
names = [r["thuat_toan"] for r in ket_qua_cv]
means = [r["acc_tb"] for r in ket_qua_cv]
sds = [r["acc_sd"] for r in ket_qua_cv]
ax.barh(names, means, xerr=sds, color=["#34495e", "#2980b9", "#27ae60", "#e67e22"], capsize=4)
for i, (m, s_) in enumerate(zip(means, sds)):
    ax.text(m + s_ + 0.006, i, f"{m:.4f}", va="center", fontsize=8)
ax.set_xlabel("Độ chính xác trung bình 5 phần (thanh sai số = độ lệch chuẩn)")
ax.set_ylabel("Thuật toán")
ax.set_xlim(0, 1.0)
ax.set_title("Độ chính xác kiểm định chéo phân tầng 5 phần")
save(fig, "B1_so_sanh_mo_hinh.png")

# --- Hình B2: thời gian huấn luyện so với chất lượng (câu hỏi nghiên cứu riêng) ---
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for r in ket_qua_cv:
    ax.scatter(r["giay_moi_phan"], r["acc_tb"], s=60)
    ax.annotate(r["thuat_toan"], (r["giay_moi_phan"], r["acc_tb"]),
                textcoords="offset points", xytext=(6, 4), fontsize=8)
ax.set_xlabel("Thời gian huấn luyện trung bình mỗi phần (giây)")
ax.set_ylabel("Độ chính xác trung bình")
ax.set_title("Chất lượng đặt cạnh thời gian huấn luyện")
save(fig, "B2_thoi_gian_va_chat_luong.png")

# --- Ma trận nhầm lẫn của mô hình tốt nhất trên tập giữ lại 20% ---
mdl_best = models[S["mo_hinh_tot_nhat"]][1]
t = time.time()
mdl_best.fit(Xtr_all, ytr_all)
S["giay_huan_luyen_holdout"] = round(time.time() - t, 1)
pred_hold = mdl_best.predict(Xte_hold)
S["acc_holdout"] = round(float((pred_hold == yte_hold.values).mean()), 4)
cmx = confusion_matrix(yte_hold, pred_hold)
S["nham_lan"] = cmx.tolist()
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(cmx, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cmx[i, j]), ha="center", va="center",
                color="white" if cmx[i, j] > cmx.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Dự đoán 0", "Dự đoán 1"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Thật 0", "Thật 1"])
ax.grid(False)
ax.set_title(f"Ma trận nhầm lẫn – {S['mo_hinh_tot_nhat']}")
save(fig, "B3_ma_tran_nham_lan.png")

# --- Gom cụm: K-means và gom cụm phân cấp (2 nguyên lý khác nhau) ---
print("  gom cụm K-means và phân cấp ...")
Xs = StandardScaler().fit_transform(Xv)
ket_qua_cum = []
Z_cluster = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    Z_cluster[("K-means", k)] = km.labels_
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xs)
    Z_cluster[("Phân cấp Ward", k)] = hc.labels_
    for ten, lab in [("K-means", km.labels_), ("Phân cấp Ward", hc.labels_)]:
        sil = silhouette_score(Xs, lab, sample_size=1500, random_state=RANDOM_STATE)
        db = davies_bouldin_score(Xs, lab)
        ari = adjusted_rand_score(yv, lab)
        ket_qua_cum.append({"phuong_phap": ten, "k": k,
                            "silhouette": round(float(sil), 4),
                            "davies_bouldin": round(float(db), 4),
                            "ari_voi_nhan": round(float(ari), 4)})
        print(f"    {ten} k={k}: sil {sil:.3f} DB {db:.3f} ARI {ari:.3f}")
save_table(pd.DataFrame(ket_qua_cum), "B_gom_cum.csv")
S["cum"] = ket_qua_cum
S["cum_tot_nhat"] = max(ket_qua_cum, key=lambda r: r["silhouette"])
S["cum_ari_cao_nhat"] = max(ket_qua_cum, key=lambda r: r["ari_voi_nhan"])

# --- Hình B4: silhouette và Davies-Bouldin theo số cụm ---
kd = pd.DataFrame(ket_qua_cum)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
for ten, color in [("K-means", "#2980b9"), ("Phân cấp Ward", "#c0392b")]:
    sub = kd[kd.phuong_phap == ten]
    axes[0].plot(sub.k, sub.silhouette, "o-", label=ten, color=color)
    axes[1].plot(sub.k, sub.davies_bouldin, "o-", label=ten, color=color)
axes[0].set_xlabel("Số cụm k"); axes[0].set_ylabel("Hệ số bóng (cao hơn là tốt hơn)")
axes[0].set_title("(a) Hệ số bóng"); axes[0].legend(fontsize=8)
axes[1].set_xlabel("Số cụm k"); axes[1].set_ylabel("Davies-Bouldin (thấp hơn là tốt hơn)")
axes[1].set_title("(b) Chỉ số Davies-Bouldin"); axes[1].legend(fontsize=8)
fig.suptitle("Chỉ số nội tại theo số cụm", fontsize=9)
save(fig, "B4_chi_so_cum.png")

# --- Hình B5: hai cụm K-means đặt trên mặt phẳng 2 đặc trưng mạnh nhất ---
lab2 = Z_cluster[("K-means", 2)]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharex=True, sharey=True)
axes[0].scatter(Xv[:, X.columns.get_loc(f1)], Xv[:, X.columns.get_loc(f2)],
                c=np.where(yv == 1, "#c0392b", "#7f8fa6"), s=7, alpha=0.4, linewidths=0)
axes[0].set_title("(a) Tô theo nhãn thật")
axes[1].scatter(Xv[:, X.columns.get_loc(f1)], Xv[:, X.columns.get_loc(f2)],
                c=lab2, cmap="viridis", s=7, alpha=0.5, linewidths=0)
axes[1].set_title("(b) Tô theo cụm K-means (k = 2)")
for ax in axes:
    ax.set_xlabel(f1); ax.set_ylabel(f2)
fig.suptitle("Cụm tìm được so với nhãn thật trên hai đặc trưng mạnh nhất", fontsize=9)
save(fig, "B5_cum_so_voi_nhan.png")

# --- Đường cong kiểm chứng cho siêu tham số độ sâu rừng ngẫu nhiên ---
print("  đường cong kiểm chứng ...")
do_sau = [1, 2, 3, 4, 6, 8, 10, 14, 18, 24, 30]
Xa, Xb, ya, yb = train_test_split(X, y.values, test_size=0.25,
                                  stratify=y.values, random_state=RANDOM_STATE)
train_sc, val_sc = [], []
for d_ in do_sau:
    rf = RandomForestClassifier(n_estimators=120, max_depth=d_, n_jobs=-1,
                                random_state=RANDOM_STATE).fit(Xa, ya)
    train_sc.append(rf.score(Xa, ya)); val_sc.append(rf.score(Xb, yb))
    print(f"    max_depth={d_}: train {train_sc[-1]:.4f} val {val_sc[-1]:.4f}")
save_table(pd.DataFrame({"max_depth": do_sau, "diem_huan_luyen": np.round(train_sc, 4),
                         "diem_kiem_chung": np.round(val_sc, 4)}), "B_duong_cong_kiem_chung.csv")
S["duong_cong"] = {"do_sau": do_sau, "train": [round(v, 4) for v in train_sc],
                   "val": [round(v, 4) for v in val_sc]}
i_best = int(np.argmax(val_sc))
S["do_sau_tot_nhat"] = do_sau[i_best]

fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.plot(do_sau, train_sc, "o-", label="Điểm huấn luyện", color="#c0392b")
ax.plot(do_sau, val_sc, "s-", label="Điểm kiểm chứng", color="#2980b9")
ax.axvspan(0.5, do_sau[2] + 0.5, color="#f39c12", alpha=0.12)
ax.axvspan(do_sau[i_best] + 0.5, max(do_sau) + 0.5, color="#8e44ad", alpha=0.10)
ax.text(do_sau[0], min(val_sc) - 0.012, "dưới khớp", fontsize=8, color="#a04000")
ax.text(do_sau[-3], 0.86, "khoảng cách\ngiữa hai đường\nnới rộng", fontsize=8, color="#5b2c6f")
ax.set_xlabel("Độ sâu tối đa của cây (max_depth)")
ax.set_ylabel("Độ chính xác")
ax.set_title("Đường cong kiểm chứng theo độ sâu rừng ngẫu nhiên")
ax.legend(fontsize=8)
save(fig, "B6_duong_cong_kiem_chung.png")

# =====================================================================
# PHẦN C. TỰ HỌC TÀI LIỆU CHUYÊN NGÀNH (1 điểm)
# =====================================================================
# Phần này là văn bản trong báo cáo; mã chỉ kiểm tra lại ba ý đã lấy từ tài liệu.
print("== PHẦN C: đối chiếu ba ý lấy từ tài liệu ==")
print("  1) Breiman (2001): rừng ngẫu nhiên giảm phương sai nhờ lấy mẫu bootstrap + chọn ngẫu nhiên cột")
print("  2) Guyon & Elisseeff (2003): chọn đặc trưng có giám sát đánh đổi thời gian lấy độ chính xác")
print("  3) Rousseeuw (1987): hệ số bóng đo mức tách cụm, dùng để chọn số cụm")

# =====================================================================
# PHẦN D + E. SỐ LIỆU CHO PHẦN TRÌNH BÀY VÀ PHÂN CÔNG
# =====================================================================
S["moi_truong"] = {"python": "3.12", "sklearn": __import__("sklearn").__version__,
                   "pandas": pd.__version__, "numpy": np.__version__,
                   "matplotlib": matplotlib.__version__}
S["thoi_gian_chay_tong"] = round(time.time() - t0, 1)

with open(os.path.join(OUT, "so_lieu.json"), "w", encoding="utf-8") as fh:
    json.dump(S, fh, ensure_ascii=False, indent=2)
print("\nXONG. Tổng thời gian:", S["thoi_gian_chay_tong"], "giây")
print("Số liệu đã ghi vào", os.path.join(OUT, "so_lieu.json"))
