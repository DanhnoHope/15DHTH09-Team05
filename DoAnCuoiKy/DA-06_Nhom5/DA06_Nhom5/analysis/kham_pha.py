"""
kham_pha.py - Phân tích khám phá dữ liệu (EDA) bộ HCV (Thành viên 1).

Chạy:  python analysis/kham_pha.py [đường_dẫn_csv]
Đầu ra:
  results/bang/*.csv      : các bảng thống kê
  results/hinh/*.png      : 8 biểu đồ thuộc 8 loại khác nhau
  results/tom_tat_EDA.txt : tóm tắt số liệu (dùng khi viết báo cáo)
Mọi số liệu trong báo cáo phải lấy từ các file này (kết quả chạy thực tế).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / "data"))
import nap  # noqa: E402

THU_MUC_HINH = GOC / "results" / "hinh"
THU_MUC_BANG = GOC / "results" / "bang"
MAU = dict(zip(nap.THU_TU_LOP, ["#4C9F70", "#E8B04B", "#4F8FC0", "#E07B39", "#B5413B"]))
TEN = nap.NHAN_HIEN_THI
BANG_MAU = [MAU[k] for k in nap.THU_TU_LOP]

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _luu(fig, ten):
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    fig.savefig(THU_MUC_HINH / ten)
    plt.close(fig)


def _df_nhan(df):
    d = df.copy()
    d["Lop"] = pd.Categorical(d[nap.COT_NHAN].map(TEN), categories=[TEN[k] for k in nap.THU_TU_LOP], ordered=True)
    return d


def hinh1_phan_bo_lop(df):
    bang = nap.thong_ke_so_luong_lop(df)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cot = ax.bar([TEN[k] for k in bang["lop"]], bang["so_mau"], color=[MAU[k] for k in bang["lop"]])
    for c, v, p in zip(cot, bang["so_mau"], bang["ty_le_%"]):
        ax.text(c.get_x() + c.get_width() / 2, v, f"{v}\n({p}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, bang["so_mau"].max() * 1.18)
    ax.set_ylabel("Số mẫu")
    ax.set_title("Hình 1. Phân bố số mẫu theo 5 lớp")
    _luu(fig, "01_phan_bo_lop.png")


def hinh2_boxplot(df):
    d = _df_nhan(df)
    fig, axes = plt.subplots(2, 5, figsize=(17, 7))
    for ax, cot in zip(axes.ravel(), nap.CAC_CHI_SO_XET_NGHIEM):
        sns.boxplot(data=d, x="Lop", y=cot, hue="Lop", palette=BANG_MAU, legend=False,
                    ax=ax, fliersize=2.5, linewidth=0.9)
        ax.set_title(f"{cot} ({nap.DON_VI[cot]})", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=40, labelsize=8)
    fig.suptitle("Hình 2. Biểu đồ hộp các chỉ số xét nghiệm theo lớp", y=1.0)
    fig.tight_layout()
    _luu(fig, "02_boxplot_chi_so.png")


def hinh3_tuong_quan(df):
    tq = df[nap.CAC_COT_SO].corr(method="pearson")
    mask = np.triu(np.ones_like(tq, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(tq, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Hình 3. Ma trận tương quan Pearson (Age và 10 chỉ số xét nghiệm)")
    _luu(fig, "03_tuong_quan.png")
    tq.round(3).rename_axis("bien").reset_index().to_csv(THU_MUC_BANG / "tuong_quan_pearson.csv", index=False)
    return tq


def hinh4_phan_tan_ast_alt(df):
    d = _df_nhan(df).dropna(subset=["AST", "ALT"])
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    sns.scatterplot(data=d, x="AST", y="ALT", hue="Lop", palette=BANG_MAU,
                    s=34, alpha=.8, edgecolor="white", linewidth=.4, ax=ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("AST (IU/L, thang log)")
    ax.set_ylabel("ALT (IU/L, thang log)")
    ax.set_title("Hình 4. Phân tán AST–ALT theo lớp")
    ax.legend(title="Lớp", fontsize=8)
    _luu(fig, "04_phan_tan_AST_ALT.png")


def hinh5_histogram(df):
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5))
    for ax, cot in zip(axes.ravel(), nap.CAC_CHI_SO_XET_NGHIEM):
        sns.histplot(df[cot].dropna(), bins=30, kde=True, color="#4F8FC0", ax=ax)
        ax.set_title(f"{cot} ({nap.DON_VI[cot]})", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Hình 5. Phân bố (histogram + KDE) của 10 chỉ số xét nghiệm", y=1.0)
    fig.tight_layout()
    _luu(fig, "05_histogram_chi_so.png")


def hinh6_du_lieu_thieu(df):
    na_cot = df.isna().sum()
    na_cot = na_cot[na_cot > 0].sort_values(ascending=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    if len(na_cot) == 0:
        a1.text(.5, .5, "Không có dữ liệu thiếu", ha="center", transform=a1.transAxes)
        a2.axis("off")
    else:
        na_lop = nap.thong_ke_NA_theo_lop(df).set_index("lop")[list(na_cot.index)]
        na_lop.index = [TEN[k] for k in na_lop.index]
        a1.bar(na_cot.index, na_cot.values, color="#B5413B")
        for i, v in enumerate(na_cot.values):
            a1.text(i, v, int(v), ha="center", va="bottom", fontsize=9)
        a1.set_ylabel("Số ô NA")
        sns.heatmap(na_lop, annot=True, fmt="d", cmap="Reds", cbar=False, ax=a2, linewidths=.5)
        a2.set_title("Số ô NA theo lớp × cột")
    a1.set_title("Số ô NA theo cột")
    fig.suptitle("Hình 6. Dữ liệu thiếu", y=1.02)
    fig.tight_layout()
    _luu(fig, "06_du_lieu_thieu.png")


def hinh7_tuoi_gioi_tinh(df):
    d = _df_nhan(df)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    sns.violinplot(data=d, x="Lop", y="Age", hue="Lop", palette=BANG_MAU, legend=False,
                   inner="quartile", cut=0, ax=a1, linewidth=.9)
    a1.set_title("Phân bố tuổi theo lớp")
    a1.set_xlabel("")
    a1.set_ylabel("Tuổi (năm)")
    a1.tick_params(axis="x", rotation=30, labelsize=8)
    ct = pd.crosstab(d["Lop"], d[nap.COT_GIOI_TINH], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, ax=a2, color=["#C97B84", "#5B7DB1"], width=.7)
    a2.set_title("Tỉ lệ giới tính theo lớp (%)")
    a2.set_xlabel("")
    a2.set_ylabel("%")
    a2.tick_params(axis="x", rotation=30, labelsize=8)
    a2.legend(title="Sex", fontsize=8)
    fig.suptitle("Hình 7. Tuổi và giới tính theo lớp", y=1.02)
    fig.tight_layout()
    _luu(fig, "07_tuoi_gioi_tinh.png")


def hinh8_trung_vi_theo_lop(df):
    """Heatmap trung vị từng chỉ số theo lớp; màu = z-score theo cột để so sánh các thang đo khác nhau."""
    med = df.groupby(nap.COT_NHAN)[nap.CAC_CHI_SO_XET_NGHIEM].median().reindex(nap.THU_TU_LOP)
    z = (med - med.mean()) / med.std(ddof=0)
    z.index = [TEN[k] for k in z.index]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.heatmap(z, annot=med.round(1).values, fmt="", cmap="vlag", center=0, linewidths=.5,
                cbar_kws={"label": "z-score của trung vị (theo cột)"}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Hình 8. Trung vị các chỉ số theo lớp (số = trung vị thực, màu = z-score theo cột)", fontsize=10)
    ax.set_ylabel("")
    _luu(fig, "08_trung_vi_theo_lop.png")
    med.round(2).rename_axis("lop").reset_index().to_csv(THU_MUC_BANG / "trung_vi_theo_lop.csv", index=False)


def main(duong_dan_csv=None):
    THU_MUC_BANG.mkdir(parents=True, exist_ok=True)
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    df = nap.nap_du_lieu(duong_dan_csv) if duong_dan_csv else nap.nap_du_lieu()

    tq = nap.thong_tin_tong_quan(df)
    kieu = nap.bang_kieu_du_lieu(df)
    lop = nap.thong_ke_so_luong_lop(df)
    na_lop = nap.thong_ke_NA_theo_lop(df)
    mo_ta = df[nap.CAC_COT_SO].describe().T.round(2).rename_axis("bien").reset_index()
    mo_ta_lop = df.groupby(nap.COT_NHAN)[nap.CAC_COT_SO].agg(["mean", "std", "min", "max"]).round(2).reindex(nap.THU_TU_LOP)
    gioi_tinh = pd.crosstab(df[nap.COT_NHAN], df[nap.COT_GIOI_TINH]).reindex(nap.THU_TU_LOP)

    kieu.to_csv(THU_MUC_BANG / "kieu_du_lieu_va_NA.csv", index=False)
    lop.to_csv(THU_MUC_BANG / "so_luong_lop.csv", index=False)
    na_lop.to_csv(THU_MUC_BANG / "NA_theo_lop.csv", index=False)
    mo_ta.to_csv(THU_MUC_BANG / "thong_ke_mo_ta.csv", index=False)
    mo_ta_lop.to_csv(THU_MUC_BANG / "thong_ke_theo_lop.csv")
    gioi_tinh.to_csv(THU_MUC_BANG / "gioi_tinh_theo_lop.csv")

    for ham in (hinh1_phan_bo_lop, hinh2_boxplot, hinh4_phan_tan_ast_alt, hinh5_histogram,
                hinh6_du_lieu_thieu, hinh7_tuoi_gioi_tinh, hinh8_trung_vi_theo_lop):
        ham(df)
    ma_tran = hinh3_tuong_quan(df)

    # Các cặp tương quan mạnh nhất (theo |r|) để nhận xét
    tam_giac = ma_tran.where(np.tril(np.ones(ma_tran.shape, dtype=bool), k=-1)).stack()
    cap = tam_giac.rename("r").reset_index()
    cap.columns = ["bien_1", "bien_2", "r"]
    cap["|r|"] = cap["r"].abs()
    cap = cap.sort_values("|r|", ascending=False).head(8).round(3)
    cap.to_csv(THU_MUC_BANG / "cap_tuong_quan_manh_nhat.csv", index=False)

    dong = ["=== TỔNG QUAN ==="] + [f"{k}: {v}" for k, v in tq.items()]
    dong.append("\n=== SỐ MẪU THEO LỚP ===\n" + lop.to_string(index=False))
    dong.append("\n=== KIỂU DỮ LIỆU & NA ===\n" + kieu.to_string(index=False))
    dong.append("\n=== NA THEO LỚP ===\n" + na_lop.to_string(index=False))
    dong.append("\n=== 8 CẶP TƯƠNG QUAN MẠNH NHẤT ===\n" + cap.to_string(index=False))
    dong.append("\n=== GIỚI TÍNH THEO LỚP ===\n" + gioi_tinh.to_string())
    van_ban = "\n".join(dong)
    (GOC / "results" / "tom_tat_EDA.txt").write_text(van_ban, encoding="utf-8")
    print(van_ban)
    print(f"\nĐã lưu bảng vào {THU_MUC_BANG} và 8 hình vào {THU_MUC_HINH}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
