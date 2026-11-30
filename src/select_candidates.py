"""Bước (b): Student sinh nhiều câu, rồi CHỌN câu bằng ontology, không cần gold.

Đầu vào: thư mục *_exec của src/teacher_exec_train.py (mỗi câu hỏi: greedy + các mẫu, đã chạy trên Neo4j).
Mỗi ứng viên được sửa bằng bộ kiểm ontology (verifier.verify) rồi chạy lại. Các cách chọn (gold chỉ dùng để chấm):
  greedy_raw / greedy_fix  : câu greedy, trước / sau khi sửa
  maj_raw / maj_fix        : bỏ phiếu đa số theo kết quả (chạy được, không rỗng), trước / sau khi sửa
                             (self-consistency, Wang và cộng sự 2023); hòa thì ưu tiên greedy
  onto_maj_fix             : như maj_fix nhưng chỉ xét ứng viên KHÔNG còn vi phạm ontology sau khi sửa
                             (nếu không còn ứng viên nào thì dùng maj_fix)
  oracle_fix               : có ít nhất một ứng viên đúng sau khi sửa (trần, dùng gold)
Báo cho k = 5 (greedy + 4 mẫu) và k = tất cả.

Chạy (Neo4j của đồ thị đang bật):
  .venv-cb/bin/python src/select_candidates.py --graph terrorist_attack --src results/cypherbench/student/sample/exec
Ghi: <src>/select_<graph>.json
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
from teacher_exec_train import rows_of, signature  # noqa: E402


def pick(cands, key_sig, key_rows):
    """Chọn theo đa số chữ ký kết quả (chạy được, không rỗng); hòa thì ưu tiên ứng viên đứng trước (greedy)."""
    votes = Counter(c[key_sig] for c in cands if c[key_sig] and c[key_rows])
    if not votes:
        return cands[0]
    top = max(votes.values())
    return next(c for c in cands if c[key_sig] and c[key_rows] and votes[c[key_sig]] == top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    onto = Ontology(a.graph)
    gold = {x["qid"]: x for x in json.load(open(ROOT / "data/cypherbench/raw/train.json")) if x["graph"] == a.graph}
    conn, cache = connector(a.graph), {}

    def run(q, x):
        if q not in cache:
            ans = x["answer_json"]
            g = rows_of(json.loads(ans) if isinstance(ans, str) else ans)
            try:
                p = rows_of([list(r.values()) for r in conn.run_query(q, timeout=60)])
                ex = 1.0 if (not p and not g) else 0.0 if (not p or not g) else \
                    float(result_eq(g, p, order_matters="order by" in x["gold_cypher"].lower()))
                cache[q] = (ex, signature(p), len(p))
            except Exception:  # noqa: BLE001
                cache[q] = (0.0, None, None)
        return cache[q]

    recs = [json.loads(l) for l in open(Path(a.src) / f"{a.graph}.jsonl")]
    res = {}
    for k in (5, None):
        st = Counter()
        for r in recs:
            x = gold[r["qid"]]
            cands = []
            for c in r["candidates"][:k] if k else r["candidates"]:
                q = c["cypher"]
                try:
                    qf, _, _ = verify(q, r["question"], onto)
                except Exception:  # noqa: BLE001
                    qf = q
                exf, sigf, nf = (c["ex"], c["sig"], c["n_rows"]) if qf == q else run(qf, x)
                left = {i.code for i in detect(qf, r["question"], onto)}
                cands.append({**c, "ex_f": exf, "sig_f": sigf, "n_f": nf, "clean": not left})
            st["n"] += 1
            st["greedy_raw"] += cands[0]["ex"]
            st["greedy_fix"] += cands[0]["ex_f"]
            st["maj_raw"] += pick(cands, "sig", "n_rows")["ex"]
            st["maj_fix"] += pick(cands, "sig_f", "n_f")["ex_f"]
            clean = [c for c in cands if c["clean"]]
            st["onto_maj_fix"] += (pick(clean, "sig_f", "n_f") if clean else pick(cands, "sig_f", "n_f"))["ex_f"]
            st["oracle_fix"] += any(c["ex_f"] for c in cands)
        n = st.pop("n")
        res[f"k={k or 'all'}"] = {m: round(100 * v / n, 2) for m, v in st.items()} | {"n": n}
        print(a.graph, f"k={k or 'all'}", res[f"k={k or 'all'}"], flush=True)
    (Path(a.src) / f"select_{a.graph}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
