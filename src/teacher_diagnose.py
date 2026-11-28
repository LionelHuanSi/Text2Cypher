"""Chẩn đoán câu Teacher sai nhưng chạy được: so kết quả pred và gold trên Neo4j (chỉ để phân tích, không đổi điểm).

Loại (gán loại ĐẦU TIÊN khớp):
  same_set_dup      : cùng tập dòng (bỏ thứ tự cột), chỉ khác số lần lặp -> sai vì thiếu/thừa DISTINCT
  col_count         : số cột khác gold (trả thừa/thiếu cột)
  pred_empty        : pred trả rỗng, gold không rỗng
  subset / superset : tập dòng pred nằm trong / chứa tập gold
  other             : khác hẳn
Chạy (Neo4j của đồ thị phải đang bật): .venv-cb/bin/python src/teacher_diagnose.py --pred_dir <dir> --graph <g>
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cb_common import connector
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "references/cypherbench"))
from cypherbench.metrics.execution_accuracy import to_hashable


def rows(conn, q):
    res = conn.run_query(q, timeout=60)
    return [tuple(sorted((str(to_hashable(v)) for v in r.values()))) for r in res], (len(res[0]) if res else None)


ap = argparse.ArgumentParser()
ap.add_argument("--pred_dir", required=True)
ap.add_argument("--graph", required=True)
a = ap.parse_args()
conn = connector(a.graph)
out = Path(a.pred_dir).parent / "diagnose" / f"{a.graph}.jsonl"
with out.open("w") as w:
    for l in open(Path(a.pred_dir) / "scored" / f"{a.graph}.jsonl"):
        r = json.loads(l)
        if r["execution_accuracy"] == 1 or r["executable"] == 0:
            continue
        try:
            g, gc = rows(conn, r["gold_cypher"]); p, pc = rows(conn, r["pred_cypher"])
            if set(g) == set(p): c = "same_set_dup"
            elif gc and pc and gc != pc: c = "col_count"
            elif not p: c = "pred_empty"
            elif set(p) < set(g): c = "subset"
            elif set(p) > set(g): c = "superset"
            else: c = "other"
        except Exception as e:  # noqa: BLE001
            c = "error"
        w.write(json.dumps({"qid": r["qid"], "graph": a.graph, "match": r["match"], "return": r["return"],
                            "cat": c, "question": r["question"], "gold": r["gold_cypher"],
                            "pred": r["pred_cypher"]}, ensure_ascii=False) + "\n")
print(a.graph, "xong")
