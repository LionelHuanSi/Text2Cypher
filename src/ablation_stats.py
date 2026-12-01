"""Kiểm định thống kê cho ablation bước sửa bằng ontology (đọc *_per_question.jsonl của src/repair_ablation.py).

Mỗi so sánh là ghép cặp trên cùng câu hỏi: khác biệt EX, khoảng tin cậy 95% bootstrap (Koehn 2004, 10.000 lần),
McNemar chính xác hai phía (Dietterich 1998). Hiệu từng câu chỉ nhận -1, 0, 1 nên bootstrap
lấy mẫu đa thức (tương đương). Nguồn: S-exec trên dev; Teacher theo từng đồ thị và gộp 8.529 câu.

Chạy: .venv-cb/bin/python src/ablation_stats.py
Ghi:  results/cypherbench/ablation/stats.json
"""
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/cypherbench/ablation"
PAIRS = [("all", "none"), ("all", "placebo_all"), ("all", "invert_all"),
         ("only_C4", "invert_only_C4"), ("only_C5", "invert_only_C5"), ("only_C5", "placebo_only_C5"),
         ("only_C1", "none"), ("only_C3", "none"), ("only_C4", "none"), ("only_C5", "none")]
SOURCES = {"S-exec dev": ["s_exec_terrorist_attack"],
           "Teacher dev": ["teacher_terrorist_attack"],
           "Teacher soccer": ["teacher_soccer"], "Teacher art": ["teacher_art"], "Teacher biology": ["teacher_biology"],
           "Teacher tổng": ["teacher_terrorist_attack", "teacher_soccer", "teacher_art", "teacher_biology"]}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot(d, n=10000, seed=0):
    """Bootstrap ghép cặp. Hiệu từng câu chỉ nhận -1, 0, 1, nên lấy lại mẫu m câu tương đương lấy mẫu đa thức
    trên số câu (-1, 0, 1); kết quả giống hệt bootstrap thường nhưng nhanh."""
    rng = np.random.default_rng(seed)
    m = len(d)
    cnt = np.array([sum(x == -1 for x in d), sum(x == 0 for x in d), sum(x == 1 for x in d)]) / m
    draws = rng.multinomial(m, cnt, size=n)
    means = np.sort((draws[:, 2] - draws[:, 0]) / m)
    return [round(100 * float(means[int(0.025 * n)]), 2), round(100 * float(means[int(0.975 * n)]), 2)]


def main():
    res = {}
    for src, files in SOURCES.items():
        rows = [json.loads(l) for f in files for l in open(D / f"{f}_per_question.jsonl")]
        res[src] = {"n": len(rows)}
        for a, b in PAIRS:
            x, y = [r[a] for r in rows], [r[b] for r in rows]
            win = sum(i > j for i, j in zip(x, y))
            lose = sum(i < j for i, j in zip(x, y))
            res[src][f"{a} - {b}"] = {"diff": round(100 * (sum(x) - sum(y)) / len(x), 2),
                                      "ci95": boot([i - j for i, j in zip(x, y)]),
                                      "win": win, "lose": lose, "mcnemar_p": float(f"{mcnemar(win, lose):.3g}")}
    (D / "stats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for src, v in res.items():
        print(f"\n{src} (n={v['n']})")
        for k, s in v.items():
            if k != "n":
                print(f"  {k:32s} {s['diff']:+6.2f} {s['ci95']}  {s['win']}/{s['lose']}  p={s['mcnemar_p']}")


if __name__ == "__main__":
    main()
