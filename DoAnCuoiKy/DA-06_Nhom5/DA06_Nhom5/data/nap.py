"""
nap.py - Module nạp và kiểm tra dữ liệu HCV (Thành viên 1).

Đầu vào : data/hcvdat0.csv
Đầu ra  : DataFrame GỐC (giữ nguyên tên cột, tên nhãn theo file CSV) và các
          hàm kiểm tra chất lượng dữ liệu trả về DataFrame/dict để lưu vào results/.

Quy ước chung của nhóm: KHÔNG đổi tên cột / tên nhãn của dữ liệu gốc.
Tên hiển thị ngắn gọn cho biểu đồ nằm trong NHAN_HIEN_THI (chỉ dùng để vẽ, không ghi đè dữ liệu).
"""
from pathlib import Path

import pandas as pd

GOC_DU_AN = Path(__file__).resolve().parents[1]
DUONG_DAN_CSV = GOC_DU_AN / "data" / "hcvdat0.csv"

CAC_CHI_SO_XET_NGHIEM = ["ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]
CAC_COT_SO = ["Age"] + CAC_CHI_SO_XET_NGHIEM
COT_NHAN = "Category"
COT_GIOI_TINH = "Sex"

# Thứ tự 5 lớp từ nhẹ đến nặng (đúng nhãn trong file gốc hcvdat0.csv)
THU_TU_LOP = [
    "0=Blood Donor",
    "0s=suspect Blood Donor",
    "1=Hepatitis",
    "2=Fibrosis",
    "3=Cirrhosis",
]
# Chỉ để hiển thị trên biểu đồ
NHAN_HIEN_THI = {
    "0=Blood Donor": "Blood Donor",
    "0s=suspect Blood Donor": "Suspect",
    "1=Hepatitis": "Hepatitis",
    "2=Fibrosis": "Fibrosis",
    "3=Cirrhosis": "Cirrhosis",
}

DON_VI = {
    "Age": "năm", "ALB": "g/L", "ALP": "IU/L", "ALT": "IU/L", "AST": "IU/L", "BIL": "µmol/L",
    "CHE": "kU/L", "CHOL": "mmol/L", "CREA": "µmol/L", "GGT": "IU/L", "PROT": "g/L",
}


def nap_du_lieu(duong_dan=DUONG_DAN_CSV):
    """Đọc hcvdat0.csv. Cột chỉ số thứ tự (không tên) được đặt tên 'X' như bản gốc của bộ dữ liệu."""
    duong_dan = Path(duong_dan)
    if not duong_dan.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {duong_dan}. Hãy đặt file hcvdat0.csv vào thư mục data/."
        )
    df = pd.read_csv(duong_dan, na_values=["NA", "", "NaN"])
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.rename(columns={df.columns[0]: "X"})
    return df


def kiem_tra_nhan(df):
    """Trả về danh sách nhãn lạ ngoài 5 lớp quy ước (rỗng nếu hợp lệ)."""
    return sorted(set(df[COT_NHAN].dropna().unique()) - set(THU_TU_LOP))


def thong_tin_tong_quan(df):
    """Số dòng, số cột, tổng ô NA, số bản ghi trùng lặp."""
    cot_du_lieu = [c for c in df.columns if c != "X"]  # bỏ cột số thứ tự khi xét trùng lặp
    return {
        "so_dong": int(df.shape[0]),
        "so_cot": int(df.shape[1]),
        "tong_o_NA": int(df.isna().sum().sum()),
        "so_dong_co_NA": int(df.isna().any(axis=1).sum()),
        "so_ban_ghi_trung_lap": int(df.duplicated(subset=cot_du_lieu).sum()),
        "nhan_la": kiem_tra_nhan(df),
    }


def bang_kieu_du_lieu(df):
    """Kiểu dữ liệu, số giá trị khác nhau, số NA, % NA theo từng cột."""
    return pd.DataFrame({
        "kieu_du_lieu": df.dtypes.astype(str),
        "so_gia_tri_khac_nhau": df.nunique(),
        "so_NA": df.isna().sum(),
        "ty_le_NA_%": (df.isna().mean() * 100).round(2),
    }).rename_axis("cot").reset_index()


def thong_ke_so_luong_lop(df):
    """Số mẫu và tỉ lệ của 5 lớp, kèm tỉ số mất cân bằng so với lớp lớn nhất."""
    dem = df[COT_NHAN].value_counts().reindex(THU_TU_LOP).fillna(0).astype(int)
    bang = pd.DataFrame({
        "lop": dem.index,
        "so_mau": dem.values,
        "ty_le_%": (dem.values / dem.sum() * 100).round(2),
    })
    lop_lon = dem.max()
    bang["ti_so_so_voi_lop_lon_nhat"] = [round(lop_lon / v, 1) if v > 0 else None for v in dem.values]
    return bang


def thong_ke_NA_theo_lop(df):
    """Số ô NA của từng cột theo lớp (phục vụ Thành viên 2 chọn cách xử lý NA)."""
    cot_co_na = [c for c in df.columns if df[c].isna().any()]
    bang = df.groupby(COT_NHAN)[cot_co_na].apply(lambda g: g.isna().sum()).reindex(THU_TU_LOP)
    bang["so_dong_co_NA"] = df.assign(_na=df.isna().any(axis=1)).groupby(COT_NHAN)["_na"].sum().reindex(THU_TU_LOP)
    bang["so_mau_lop"] = df[COT_NHAN].value_counts().reindex(THU_TU_LOP)
    return bang.rename_axis("lop").reset_index()


if __name__ == "__main__":
    du_lieu = nap_du_lieu()
    print(thong_tin_tong_quan(du_lieu))
    print(bang_kieu_du_lieu(du_lieu).to_string(index=False))
    print(thong_ke_so_luong_lop(du_lieu).to_string(index=False))
