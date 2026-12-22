"""Bước 2: huấn luyện residual action model bằng engine T (MJX) + nhãn sai phân.

Lưu: results/residual_params.json (trọng số MLP + lịch sử huấn luyện)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asapmini import experiment as X
from asapmini import train as T


def main():
    cfg = X.load_config()
    t0 = time.time()
    sources = {}
    for s in cfg["seeds"]:
        sources[s] = X.run_source(cfg, s)
    print(f"Đã chạy lại engine S cho {len(sources)} seed ({time.time()-t0:.1f}s)")

    params, meta = T.train_residual(cfg, sources, rounds=3, n_states=400,
                                    epochs=250, seed=0)
    payload = T.params_to_json(params, meta)
    X.save_json(X.ROOT / "results" / "residual_params.json", payload)
    print("\nĐã lưu results/residual_params.json")
    print(f"  số tham số MLP        : {meta['n_params']}")
    print(f"  mean |delta*| vòng 2  : {meta['history'][-1]['mean_abs_label']:.2f} N*m")
    print(f"  thời gian huấn luyện  : {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
