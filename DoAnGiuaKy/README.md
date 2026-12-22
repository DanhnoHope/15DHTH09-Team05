# HR-15 ASAP — Mã nguồn phần Thành viên 4 (Đánh giá & Phân tích)

Thí nghiệm **sim2sim** so sánh **Baseline (không residual)** và **Residual (có hiệu chỉnh)**
trên cùng một policy, cùng task, cùng điều kiện — để trả lời câu hỏi: *mô hình hành động
phần dư giảm được bao nhiêu sai số?*

- **Engine S — "thực tế giả lập" (mốc tham chiếu):** MuJoCo C (`mujoco.mj_step`), tham số vật lý gốc.
- **Engine T — "mô phỏng cần hiệu chỉnh":** MJX (`mujoco.mjx`, JAX), tham số vật lý bị lệch.
- **Robot:** `biped6` — biped rút gọn 7 khớp truyền động + gốc tự do (do nhóm tự dựng MJCF).
- **Task:** squat–stand bám quỹ đạo khớp nominal 5 s, policy là bộ điều khiển PD.

> ⚠️ Đây là **mô hình thu nhỏ để kiểm chứng cơ chế**, KHÔNG phải bản tái lập ASAP.
> Repo chính thức của ASAP cần Isaac Gym / IsaacLab / Genesis và GPU NVIDIA.

---

## 1. Cài đặt

Yêu cầu: Python ≥ 3.10, không cần GPU (chạy CPU được), ~2 GB dung lượng.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install numpy matplotlib
pip install "mujoco==3.3.7" "mujoco-mjx==3.3.7" "jax[cpu]==0.4.38"
# chỉ cần cho việc sinh báo cáo/slide/bảng:
pip install python-docx python-pptx openpyxl
```

Kiểm tra môi trường (nhanh, ~15 s):

```bash
python scripts/00_smoke_test.py
```

Kỳ vọng: robot squat rồi đứng lại được (`fallen=False`), pelvis hạ từ 0.78 m xuống ~0.685 m;
hai engine lệch nhau rất nhỏ khi cùng tham số.

## 2. Chạy lại toàn bộ thí nghiệm (thứ tự bắt buộc)

```bash
python scripts/01_baseline.py             # baseline + phân rã sơ bộ  (~15 s)
python scripts/02_train_residual.py       # huấn luyện residual MLP   (~95 s)
python scripts/03_evaluate.py --model mlp # đánh giá MLP (ra kết quả âm, ~70 s)
python scripts/04_fit_linear_residual.py  # fit residual tuyến tính    (~3 phút)
python scripts/04_fit_linear_residual.py --refine   # tinh chỉnh      (~2 phút)
python scripts/03_evaluate.py --model linear        # ĐÁNH GIÁ CHÍNH  (~70 s)
python scripts/05_physics_sweep.py        # quét tham số vật lý        (~3 phút)
python scripts/08_error_decomposition.py  # phân rã engine vs tham số  (~90 s)
python scripts/06_make_figures.py         # vẽ 6 hình                  (~5 s)
python scripts/07_verify_consistency.py   # 51 kiểm tra nhất quán      (~10 s)
python scripts/09_build_docs.py           # sinh DOCX/PPTX/XLSX        (~10 s)
```

Tổng thời gian trên 2 vCPU / 4 GB RAM: khoảng **12–15 phút**.

## 3. Kết quả chính (tự chạy, 5 seed)

| Chỉ số | Baseline | Residual | Giảm |
|---|---|---|---|
| E_g-mpjpe (mm) | 78.24 ± 38.51 | 19.47 ± 9.86 | **75.1 %** |
| E_mpjpe (mm) | 52.66 ± 23.99 | 15.05 ± 7.71 | **71.4 %** |
| E_vel (m/s) | 0.1633 | 0.0219 | **86.6 %** |
| E_acc (m/s²) | 0.7562 | 0.0457 | **94.0 %** |
| Success (không ngã) | 20 % | **100 %** | +80 điểm % |

Xem `results/eval_linear.json`, `results/physics_sweep.json`,
`results/error_decomposition.json`, hình trong `figures/`.

## 4. Cấu trúc

```
asapmini/    thư viện: model, reference, engines, policy, residual, rollout,
             metrics, train, experiment
scripts/     các bước 00 → 09 (xem bảng trên)
config/      experiment.json — tham số thí nghiệm
results/     JSON số liệu + quỹ đạo .npz (tái dùng để vẽ hình, không cần chạy lại)
figures/     6 hình PNG
```

## 5. Ghi chú kỹ thuật đáng lưu ý

- **Không dùng autodiff qua MJX được:** bộ giải Newton dùng `jax.lax.while_loop` với
  điều kiện dừng động → reverse-mode autodiff báo lỗi; bản scan thay thế cho gradient NaN.
  Vì vậy residual MLP được huấn luyện bằng **nhãn sai phân hữu hạn** (khớp gia tốc một bước).
- **Residual tuyến tính** (3 hệ số, chọn trên closed-loop, train seed 0–2) là mô hình cho
  kết quả chính; đánh giá độc lập trên seed 3–4.
- **MJX không bit-identical giữa các tiến trình:** lệch tối đa 0,28 mm (≤0,4 % sai số baseline).
  `07_verify_consistency.py` dùng dung sai 5e-4 m cho phép so sánh này và in ra độ lệch cụ thể.
- **Không** so sánh trực tiếp bất kỳ con số nào ở đây với bảng trong bài báo ASAP
  (khác robot, khác reference, khác bộ dữ liệu).

## 6. Giấy phép & trích dẫn

Mã do nhóm HR-15 viết cho đồ án học phần. Bài báo và repo tham khảo:

1. T. He et al., *ASAP: Aligning Simulation and Real-World Physics for Learning Agile
   Humanoid Whole-Body Skills*, arXiv:2502.01143, RSS 2025.
2. https://github.com/LeCAR-Lab/ASAP (MIT License).
