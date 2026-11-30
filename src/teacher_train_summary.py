"""Tổng hợp bước A: chất lượng dữ liệu Teacher trên đồ thị train (gold chỉ dùng để ĐO, không dùng để chọn dữ liệu).

Đọc results/cypherbench/teacher/gemma-4-31b-it/train_exec/<graph>.jsonl (do src/teacher_exec_train.py ghi).
Báo cáo theo đồ thị và tổng:
  - greedy EX; oracle@5 (ít nhất 1 trong 5 ứng viên đúng: trần của mọi cách chọn không cần gold)
  - chọn theo đa số kết quả (không cần gold): EX của câu được chọn
  - bộ lọc không cần gold của kế hoạch (chạy được, không rỗng, cùng kết quả với đa số, đa số >= --min_agree):
    số câu giữ lại và tỷ lệ đúng trong số giữ lại (độ chính xác của dữ liệu chưng cất)
  - loại sai của câu greedy sai; tỷ lệ bị bộ kiểm ontology (6 luật C1-C4) báo trên câu đúng / câu sai
Ghi: results/cypherbench/teacher/gemma-4-31b-it/train_exec/summary.json
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ontology.verifier import Ontology, detect  # noqa: E402

SRC = Path(sys.argv[sys.argv.index("--src") + 1]) if "--src" in sys.argv else ROOT / "results/cypherbench/teacher/gemma-4-31b-it/train_exec"
KEEP = {"S_DIRECTION": "C1", "S_ENDPOINT": "C1", "S_UNKNOWN": "C2", "S_REL_TYPE": "C2", "O_TIME_EQ": "C3",
        "O_TIME_OPEN": "C3", "O_TIME_CURRENT": "C3", "O_OPTIONAL": "C4"}


def majority(cands):
    """Chữ ký kết quả được nhiều ứng viên (chạy được, không rỗng) cho nhất; hoà thì ưu tiên chữ ký của greedy."""
    sigs = Counter(c["sig"] for c in cands if c["sig"] and c["n_rows"])
    if not sigs:
        return None, 0
    top = max(sigs.values())
    best = [s for s, n in sigs.items() if n == top]
    g = cands[0]["sig"]
    return (g if g in best else best[0]), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_agree", type=int, default=3)
    ap.add_argument("--src", default=None)
    a = ap.parse_args()
    res, tot = {}, Counter()
    cats_all, onto_all = Counter(), Counter()
    for f in sorted(SRC.glob("*.jsonl")):
        g = f.stem
        onto = Ontology(g)
        st, cats, ont = Counter(), Counter(), Counter()
        for line in open(f):
            r = json.loads(line)
            c = r["candidates"]
            st["n"] += 1
            st["greedy_ex"] += c[0]["ex"]
            st["oracle"] += any(x["ex"] for x in c)
            sig, votes = majority(c)
            chosen = next((x for x in c if x["sig"] == sig), c[0]) if sig else c[0]
            st["majority_ex"] += chosen["ex"]
            if sig and votes >= min(a.min_agree, len(c)):
                st["kept"] += 1
                st["kept_correct"] += chosen["ex"]
            if not c[0]["ex"]:
                cats[c[0]["cat"]] += 1
            flagged = bool({i.code for i in detect(c[0]["cypher"], r["question"], onto)} & set(KEEP))
            key = "correct" if c[0]["ex"] else "wrong"
            ont[f"{key}_n"] += 1
            ont[f"{key}_flagged"] += flagged
        n = st["n"]
        res[g] = {"n": n, "greedy_EX": round(100 * st["greedy_ex"] / n, 2),
                  "oracle@5": round(100 * st["oracle"] / n, 2),
                  "majority_EX": round(100 * st["majority_ex"] / n, 2),
                  "filter_kept": st["kept"], "filter_kept_pct": round(100 * st["kept"] / n, 2),
                  "filter_precision": round(100 * st["kept_correct"] / max(st["kept"], 1), 2),
                  "greedy_wrong_by_cat": dict(cats.most_common()),
                  "ontology_flag_rate_correct": round(100 * ont["correct_flagged"] / max(ont["correct_n"], 1), 2),
                  "ontology_flag_rate_wrong": round(100 * ont["wrong_flagged"] / max(ont["wrong_n"], 1), 2),
                  "ontology_flagged_wrong": ont["wrong_flagged"]}
        for k in ["n", "greedy_ex", "oracle", "majority_ex", "kept", "kept_correct"]:
            tot[k] += st[k]
        cats_all.update(cats)
        onto_all.update(ont)
    n = tot["n"]
    res["TOTAL"] = {"n": n, "greedy_EX": round(100 * tot["greedy_ex"] / n, 2),
                    "oracle@5": round(100 * tot["oracle"] / n, 2),
                    "majority_EX": round(100 * tot["majority_ex"] / n, 2),
                    "filter_kept": tot["kept"], "filter_kept_pct": round(100 * tot["kept"] / n, 2),
                    "filter_precision": round(100 * tot["kept_correct"] / max(tot["kept"], 1), 2),
                    "greedy_wrong_by_cat": dict(cats_all.most_common()),
                    "ontology_flag_rate_correct": round(100 * onto_all["correct_flagged"] / max(onto_all["correct_n"], 1), 2),
                    "ontology_flag_rate_wrong": round(100 * onto_all["wrong_flagged"] / max(onto_all["wrong_n"], 1), 2),
                    "ontology_flagged_wrong": onto_all["wrong_flagged"]}
    (SRC / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
