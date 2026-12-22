# DA-06 HCV – Thành viên 4

## Cài đặt
```bash
python -m pip install -r requirements.txt
```

## Chạy thực nghiệm
```bash
python experiments/chay.py
python experiments/gom_cum.py
```

## Chạy phần PCA/LDA của thành viên 3
```bash
python run_member3.py --data data/hcvdat0.csv --target Category
```

## Chạy EDA của thành viên 1
```bash
python analysis/kham_pha.py data/hcvdat0.csv
```

## Chạy mô hình Softmax/Logistic của thành viên 2
```bash
python main_thanhvien2.py
```

Các kết quả được lưu trong `results/` và `results/hinh/`. Thí nghiệm lớp hiếm chỉ bổ sung mẫu trong tập train bằng bootstrap có hoàn lại; tập test được giữ cố định. Với gom cụm, Category không được đưa vào KMeans; nhãn chỉ được dùng hậu kiểm để tính ARI.

Ứng dụng Streamlit gốc của thành viên 2 được lưu tại `app/app_thanhvien2.py`; cần cài `streamlit` nếu muốn chạy giao diện.

## Lưu ý khi tổng hợp kết quả
- `experiments/chay.py` dùng train/test 80/20 để thống nhất với Thành viên 2.
- `run_member3.py` theo cấu hình gốc dùng train/test 75/25. Không gộp trực tiếp các chỉ số từ hai cấu hình thành một bảng so sánh duy nhất.
- `run_member3.py` in số điều kiện `cond(S_W)` và khảo sát epsilon. Trong lần chạy 75/25 hiện tại, `cond(S_W) = 5.2213`; cần ghi rõ đây là kết quả theo cấu hình của module Thành viên 3.
- Tập test 80/20 có đúng 1 mẫu Suspect; kết quả cho lớp này rất nhạy với từng dự đoán. Báo cáo cần nêu hạn chế này.
- Streamlit chưa được cài trong môi trường thực thi ban đầu; cần cài dependencies trước khi demo giao diện.

## Video thuyết trình và demo
- Video thuyết trình: https://drive.google.com/drive/folders/159inp5ji1fZh9eH-Ig69kUCWjp3YIl4c
- Video demo: https://drive.google.com/drive/folders/1WZfYDfNxHV30asVSEVifXv3iVM60qg5m?usp=sharing
