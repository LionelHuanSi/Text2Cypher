"""Bước A (Giai đoạn 2): chạy mọi câu ứng viên của Teacher trên đồ thị train và so với gold.

Ứng viên của mỗi câu hỏi: 1 câu greedy (B_greedy / C_greedy) + 4 câu lấy mẫu (B_sample). Câu trùng nhau chỉ chạy một lần.
Gold lấy từ answer_json của tác giả (đã kiểm khớp 100% với Neo4j, results/cypherbench/gold_check/), không chạy lại.
So khớp giống code chấm EX của CypherBench: đa tập dòng; xét thứ tự khi gold có ORDER BY.

Mỗi ứng viên ghi: ex (0/1), lỗi chạy, số dòng, chữ ký kết quả (để bỏ phiếu đa số không cần gold), loại sai so với gold.
Loại sai: same_set_dup | col_count | pred_empty | subset | superset | other | error (giống src/teacher_diagnose.py).

Chạy (Neo4j của đồ thị phải đang bật):
  .venv-cb/bin/python src/teacher_exec_train.py --graph soccer [--limit 20]
Ghi: results/cypherbench/teacher/gemma-4-31b-it/train_exec/<graph>.jsonl (tiếp tục được nếu bị ngắt)
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "references/cypherbench"))
from cb_common import connector  # noqa: E402
from cypherbench.metrics.execution_accuracy import result_eq, to_hashable, unorder_row  # noqa: E402



def rows_of(x):
    return [tuple(to_hashable(v) for v in r) for r in x]


def signature(rows):
    """Chữ ký kết quả không phụ thuộc thứ tự dòng và thứ tự cột (để bỏ phiếu đa số giữa các ứng viên)."""
    return hashlib.sha1(repr(sorted(repr(unorder_row(r)) for r in rows)).encode()).hexdigest()[:16]


def category(gold, pred):
    gs, ps = {unorder_row(r) for r in gold}, {unorder_row(r) for r in pred}
    if gs == ps:
        return "same_set_dup"
    if gold and pred and len(gold[0]) != len(pred[0]):
        return "col_count"
    if not pred:
        return "pred_empty"
    if ps < gs:
        return "subset"
    if ps > gs:
        return "superset"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--src", default=str(ROOT / "runpod/out"), help="thư mục chứa {B,C}_greedy.jsonl, B_sample.jsonl")
    ap.add_argument("--dst", default=str(ROOT / "results/cypherbench/teacher/gemma-4-31b-it/train_exec"))
    a = ap.parse_args()
    OUT, DST = Path(a.src), Path(a.dst)
    task = "C" if a.graph == "terrorist_attack" else "B"
    gold = {x["qid"]: x for x in json.load(open(ROOT / "data/cypherbench/raw/train.json")) if x["graph"] == a.graph}
    greedy = {r["qid"]: r for r in map(json.loads, open(OUT / f"{task}_greedy.jsonl")) if r["graph"] == a.graph}
    samples = {}
    if task == "B" and (OUT / "B_sample.jsonl").exists():
        samples = {r["qid"]: r for r in map(json.loads, open(OUT / "B_sample.jsonl")) if r["graph"] == a.graph}
    qids = list(greedy)
    if a.limit:
        qids = qids[:a.limit]
    DST.mkdir(parents=True, exist_ok=True)
    path = DST / f"{a.graph}.jsonl"
    done = {json.loads(l)["qid"] for l in open(path)} if path.exists() else set()
    conn = connector(a.graph)
    t0, n_exec, stats = time.time(), 0, Counter()
    with path.open("a") as w:
        for i, qid in enumerate(qids, 1):
            if qid in done:
                continue
            x = gold[qid]
            ans = x["answer_json"]
            g_rows = rows_of(json.loads(ans) if isinstance(ans, str) else ans)
            order = "order by" in x["gold_cypher"].lower()
            cands = [("greedy", greedy[qid]["pred_cypher"])]
            cands += [(f"sample{j}", s["pred_cypher"]) for j, s in enumerate(samples.get(qid, {}).get("samples", []))]
            cache, out = {}, []
            for kind, q in cands:
                if q not in cache:
                    rec = {"error": None}
                    try:
                        res = conn.run_query(q, timeout=a.timeout)
                        p_rows = rows_of([list(r.values()) for r in res])
                        if not p_rows and not g_rows:
                            ex = 1.0
                        elif not p_rows or not g_rows:
                            ex = 0.0
                        else:
                            ex = float(result_eq(g_rows, p_rows, order_matters=order))
                        rec.update(ex=ex, n_rows=len(p_rows), sig=signature(p_rows),
                                   cat=None if ex == 1 else category(g_rows, p_rows))
                    except Exception as e:  # noqa: BLE001
                        rec.update(ex=0.0, n_rows=None, sig=None, cat="error", error=type(e).__name__)
                    cache[q] = rec
                    n_exec += 1
                out.append({"kind": kind, "cypher": q, **cache[q]})
            stats["greedy_ex"] += out[0]["ex"]
            stats["n"] += 1
            w.write(json.dumps({"qid": qid, "graph": a.graph, "question": x["nl_question"],
                                "gold_cypher": x["gold_cypher"], "candidates": out}, ensure_ascii=False) + "\n")
            w.flush()
            if i % 200 == 0:
                print(f"{a.graph}: {i}/{len(qids)} | greedy EX {stats['greedy_ex'] / stats['n']:.3f} | "
                      f"đã chạy {n_exec} câu | {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"graph": a.graph, "questions_this_run": stats["n"], "executed": n_exec,
                      "greedy_ex": round(stats["greedy_ex"] / max(stats["n"], 1), 4),
                      "seconds": round(time.time() - t0)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
