"""So ghép cặp các nhánh Student trên dev (chạy thử chưng cất).

Với mỗi nhánh (results/cypherbench/student/pilot/<arm>/terrorist_attack.jsonl) và mỗi câu hỏi:
  ex_raw   : EX của câu Student sinh
  ex_fix   : EX sau khi sửa bằng ontology lúc chạy (verifier.verify, C1-C5); chạy lại câu đã sửa trên Neo4j
  cat, issues: loại sai so với gold, mã vi phạm của bộ kiểm
Báo: EX, khác biệt ghép cặp (bootstrap 95%, McNemar chính xác), bảng thắng/thua, phân loại lỗi, mã vi phạm.

Chạy (Neo4j terrorist_attack đang bật):
  .venv-cb/bin/python src/pilot_compare.py --arms exec onto_plan
Ghi: results/cypherbench/student/pilot/compare.json và per_question.jsonl
"""
import argparse
import json
import random
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "references/cypherbench"))
from cb_common import connector  # noqa: E402
from cypherbench.metrics.execution_accuracy import result_eq  # noqa: E402
from ontology.verifier import Ontology, detect, verify  # noqa: E402
from teacher_exec_train import category, rows_of  # noqa: E402

G = "terrorist_attack"
DIR = ROOT / "results/cypherbench/student/pilot"


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(a, b, n=10000, seed=0):
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    m = len(d)
    s = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return round(100 * s[int(0.025 * n)], 2), round(100 * s[int(0.975 * n)], 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["exec", "onto_plan"])
    a = ap.parse_args()
    onto = Ontology(G)
    gold = {x["qid"]: x for x in json.load(open(ROOT / "data/cypherbench/raw/train.json")) if x["graph"] == G}
    conn, cache = connector(G), {}

    def run(q, x):
        if q not in cache:
            ans = x["answer_json"]
            g = rows_of(json.loads(ans) if isinstance(ans, str) else ans)
            try:
                p = rows_of([list(r.values()) for r in conn.run_query(q, timeout=60)])
                ex = 1.0 if (not p and not g) else 0.0 if (not p or not g) else \
                    float(result_eq(g, p, order_matters="order by" in x["gold_cypher"].lower()))
                cache[q] = (ex, None if ex else category(g, p))
            except Exception:  # noqa: BLE001
                cache[q] = (0.0, "error")
        return cache[q]

    per = {}
    for arm in a.arms:
        for r in map(json.loads, open(DIR / arm / f"{G}.jsonl")):
            x, c0 = gold[r["qid"]], r["candidates"][0]
            q = c0["cypher"]
            try:
                qf, applied, _ = verify(q, r["question"], onto)
            except Exception:  # noqa: BLE001
                qf, applied = q, []
            exf, catf = run(qf, x) if qf != q else (c0["ex"], c0["cat"])
            per.setdefault(r["qid"], {"question": r["question"], "gold": x["gold_cypher"]})[arm] = {
                "cypher": q, "ex_raw": c0["ex"], "cat": c0["cat"], "fixed": qf if qf != q else None,
                "applied": [s.split(":")[0] for s in applied], "ex_fix": exf, "cat_fix": catf,
                "issues": sorted({i.code for i in detect(q, r["question"], onto)})}
    qids = sorted(per)
    res = {"n": len(qids), "arms": {}}
    for arm in a.arms:
        v = [per[q][arm] for q in qids]
        res["arms"][arm] = {
            "EX_raw": round(100 * sum(p["ex_raw"] for p in v) / len(v), 2),
            "EX_fix": round(100 * sum(p["ex_fix"] for p in v) / len(v), 2),
            "with_issue": sum(bool(p["issues"]) for p in v),
            "issue_codes": dict(Counter(c for p in v for c in p["issues"]).most_common()),
            "wrong_cat_raw": dict(Counter(p["cat"] for p in v if not p["ex_raw"]).most_common()),
            "wrong_cat_fix": dict(Counter(p["cat_fix"] for p in v if not p["ex_fix"]).most_common())}
    base = a.arms[0]
    for arm in a.arms[1:]:
        for k in ("ex_raw", "ex_fix"):
            x = [per[q][arm][k] for q in qids]
            y = [per[q][base][k] for q in qids]
            win = sum(1 for i, j in zip(x, y) if i > j)
            lose = sum(1 for i, j in zip(x, y) if i < j)
            res[f"{arm}-{base}_{k}"] = {"diff": round(100 * (sum(x) - sum(y)) / len(x), 2), "ci95": boot(x, y),
                                        "win": win, "lose": lose, "mcnemar_p": mcnemar(win, lose)}
    (DIR / "compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(DIR / "per_question.jsonl", "w") as f:
        for q in qids:
            f.write(json.dumps({"qid": q, **per[q]}, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
