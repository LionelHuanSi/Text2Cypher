"""Kiểm câu gold của một đồ thị: chạy gold_cypher trên Neo4j cục bộ và so với answer_json trong dữ liệu gốc.

Mục đích: chắc chắn đồ thị nạp đúng bản của tác giả trước khi dùng làm nguồn lọc dữ liệu chưng cất.
So khớp giống code chấm EX của CypherBench: đa tập dòng, không xét thứ tự dòng; giá trị chuyển bằng to_hashable.

Chạy (Neo4j của đồ thị phải đang bật):
  .venv-cb/bin/python src/cb_verify_gold.py --graph biology [--split train]
Ghi: results/cypherbench/gold_check/<graph>.json
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "references/cypherbench"))
from cb_common import connector  # noqa: E402
from cypherbench.metrics.execution_accuracy import result_eq, to_hashable  # noqa: E402


def norm_rows(rows):
    return [tuple(to_hashable(v) for v in r) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0, help="chỉ kiểm N câu đầu (chạy thử)")
    a = ap.parse_args()
    data = [x for x in json.load(open(ROOT / f"data/cypherbench/raw/{a.split}.json")) if x["graph"] == a.graph]
    if a.limit:
        data = data[:a.limit]
    conn = connector(a.graph)
    stats, bad = Counter(), []
    t0 = time.time()
    for i, x in enumerate(data, 1):
        try:
            res = conn.run_query(x["gold_cypher"], timeout=a.timeout)
            got = norm_rows([list(r.values()) for r in res])
            ans = x["answer_json"]
            exp = norm_rows(json.loads(ans) if isinstance(ans, str) else ans)
            if not got and not exp:
                ok = True
            elif not got or not exp:
                ok = False
            else:
                ok = result_eq(exp, got, order_matters=False)
            stats["match" if ok else "mismatch"] += 1
            if not ok:
                bad.append({"qid": x["qid"], "n_expected": len(exp), "n_got": len(got)})
        except Exception as e:  # noqa: BLE001
            stats["error"] += 1
            bad.append({"qid": x["qid"], "error": repr(e)[:200]})
        if i % 500 == 0:
            print(f"{a.graph}: {i}/{len(data)} {dict(stats)} {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results/cypherbench/gold_check"
    out.mkdir(parents=True, exist_ok=True)
    rep = {"graph": a.graph, "split": a.split, "n": len(data), **dict(stats),
           "seconds": round(time.time() - t0), "problems": bad}
    (out / f"{a.graph}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "problems"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
