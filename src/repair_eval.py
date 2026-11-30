"""Chặng 1 (dữ liệu): đo tác dụng của việc SỬA câu bằng ontology trước khi dùng làm dữ liệu chưng cất.

Với câu greedy của mỗi câu hỏi (Teacher hoặc Student, đọc từ thư mục *_exec của src/teacher_exec_train.py):
  - c5 : chỉ áp luật C5 (O_CARDINALITY, thêm WITH DISTINCT theo nút trả về)
  - all: áp mọi luật sửa tự động của bộ kiểm (verifier.verify: C1-C5 và lỗi schema sửa được)
Chỉ chạy lại câu bị sửa; câu không bị sửa giữ nguyên kết quả cũ. Gold chỉ dùng để ĐO (sửa không cần gold).
Báo: số câu bị sửa; trong đó đúng -> sai (hỏng), sai -> đúng (cứu được); EX trước / sau.

Chạy (Neo4j của đồ thị phải đang bật):
  .venv-cb/bin/python src/repair_eval.py --graph soccer [--src <thư mục _exec>] [--limit 50]
Ghi: <src>/repair/<graph>.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "references/cypherbench"))
from cb_common import connector  # noqa: E402
from cypherbench.metrics.execution_accuracy import result_eq  # noqa: E402
from ontology.verifier import Ontology, detect, verify  # noqa: E402
from teacher_exec_train import rows_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--src", default=str(ROOT / "results/cypherbench/teacher/gemma-4-31b-it/train_exec"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=60)
    a = ap.parse_args()
    src = Path(a.src)
    onto = Ontology(a.graph)
    gold = {x["qid"]: x for x in json.load(open(ROOT / "data/cypherbench/raw/train.json")) if x["graph"] == a.graph}
    recs = [json.loads(l) for l in open(src / f"{a.graph}.jsonl")]
    if a.limit:
        recs = recs[:a.limit]
    conn, cache = connector(a.graph), {}

    def ex_of(q, x):
        if q not in cache:
            ans = x["answer_json"]
            g = rows_of(json.loads(ans) if isinstance(ans, str) else ans)
            try:
                p = rows_of([list(r.values()) for r in conn.run_query(q, timeout=a.timeout)])
                cache[q] = 1.0 if (not p and not g) else 0.0 if (not p or not g) else \
                    float(result_eq(g, p, order_matters="order by" in x["gold_cypher"].lower()))
            except Exception:  # noqa: BLE001
                cache[q] = 0.0
        return cache[q]

    st = {k: Counter() for k in ("c5", "all")}
    examples = {k: [] for k in st}
    for r in recs:
        x, c0 = gold[r["qid"]], r["candidates"][0]
        q, before = c0["cypher"], c0["ex"]
        fixed = {}
        c5 = [i for i in detect(q, r["question"], onto) if i.code == "O_CARDINALITY" and i.fix]
        if c5:
            try:
                fixed["c5"] = c5[0].fix(q)
            except Exception:  # noqa: BLE001
                pass
        try:
            q_all, applied, _ = verify(q, r["question"], onto)
            if q_all != q:
                fixed["all"] = q_all
        except Exception:  # noqa: BLE001
            pass
        for k in st:
            s = st[k]
            s["n"] += 1
            s["before"] += before
            if k in fixed and fixed[k] != q:
                after = ex_of(fixed[k], x)
                s["changed"] += 1
                s["changed_was_correct"] += before
                s["broken"] += before == 1 and after == 0
                s["rescued"] += before == 0 and after == 1
                s["after"] += after
                if (before != after) and len(examples[k]) < 6:
                    examples[k].append({"question": r["question"], "before": q, "after": fixed[k], "ex": [before, after]})
            else:
                s["after"] += before
    out = {}
    for k, s in st.items():
        n = s["n"]
        out[k] = {"n": n, "EX_before": round(100 * s["before"] / n, 2), "EX_after": round(100 * s["after"] / n, 2),
                  "changed": s["changed"], "changed_was_correct": s["changed_was_correct"],
                  "rescued": s["rescued"], "broken": s["broken"], "examples": examples[k]}
    (src / "repair").mkdir(exist_ok=True)
    (src / "repair" / f"{a.graph}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(a.graph, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "examples"} for k, v in out.items()}))


if __name__ == "__main__":
    main()
