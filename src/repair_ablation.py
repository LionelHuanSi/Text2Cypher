"""Ablation bước sửa bằng ontology lúc chạy: từng ràng buộc góp bao nhiêu, và ontology placebo.

Ràng buộc -> mã luật SỬA ĐƯỢC của bộ kiểm (src/ontology/verifier.py):
  C1 chiều/kiểu  : S_DIRECTION                   (tầng schema)
  C2 tồn tại     : S_REL_TYPE                    (tầng schema)
  C3 thời gian   : O_TIME_EQ, O_TIME_OPEN, O_TIME_MISSING, O_TIME_CURRENT   (tầng ontology)
  C4 tùy chọn    : O_OPTIONAL                    (tầng ontology)
  C5 bản số      : O_CARDINALITY                 (tầng ontology)
Cấu hình: none | only_Ck | all_minus_Ck | all, với ontology thật; và all, only_C3/C4/C5 với ontology placebo
(dữ kiện ontology xáo giữa các quan hệ, schema giữ nguyên; Ontology(placebo=True)); và all, only_C4/C5 với
ontology đảo ngược (bản số một <-> nhiều, bắt buộc <-> tùy chọn; Ontology(invert=True)).
Gold chỉ dùng để chấm.

Chạy (Neo4j của đồ thị đang bật):
  .venv-cb/bin/python src/repair_ablation.py --graph terrorist_attack --src results/cypherbench/student/pilot/exec --name s_exec
Ghi: results/cypherbench/ablation/<name>_<graph>.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "references/cypherbench"))
from cb_common import connector  # noqa: E402
from cypherbench.metrics.execution_accuracy import result_eq  # noqa: E402
from ontology.verifier import Ontology, detect  # noqa: E402
from teacher_exec_train import rows_of  # noqa: E402

GROUPS = {"C1": {"S_DIRECTION"}, "C2": {"S_REL_TYPE"},
          "C3": {"O_TIME_EQ", "O_TIME_OPEN", "O_TIME_MISSING", "O_TIME_CURRENT"},
          "C4": {"O_OPTIONAL"}, "C5": {"O_CARDINALITY"}}
ALL = set().union(*GROUPS.values())


def verify_only(q, question, onto, allowed, max_rounds=8):
    """Như verifier.verify nhưng chỉ áp các luật sửa có mã trong `allowed`."""
    applied = []
    for _ in range(max_rounds):
        fixable = [i for i in detect(q, question, onto) if i.fix and i.code in allowed]
        if not fixable:
            break
        try:
            new = fixable[0].fix(q)
        except Exception:  # noqa: BLE001
            break
        if new == q:
            break
        q = new
        applied.append(fixable[0].code)
    return q, applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--src", required=True, help="thư mục *_exec chứa <graph>.jsonl")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    real, plac, inv = Ontology(a.graph), Ontology(a.graph, placebo=True), Ontology(a.graph, invert=True)
    configs = [("none", real, set())]
    configs += [(f"only_{k}", real, v) for k, v in GROUPS.items()]
    configs += [(f"all_minus_{k}", real, ALL - v) for k, v in GROUPS.items()]
    configs += [("all", real, ALL), ("placebo_all", plac, ALL)]
    configs += [(f"placebo_only_{k}", plac, GROUPS[k]) for k in ("C3", "C4", "C5")]
    configs += [("invert_all", inv, ALL)] + [(f"invert_only_{k}", inv, GROUPS[k]) for k in ("C4", "C5")]
    gold = {x["qid"]: x for x in json.load(open(ROOT / "data/cypherbench/raw/train.json")) if x["graph"] == a.graph}
    recs = [json.loads(l) for l in open(Path(a.src) / f"{a.graph}.jsonl")]
    conn, cache = connector(a.graph), {}

    def ex(q, x):
        if q not in cache:
            ans = x["answer_json"]
            g = rows_of(json.loads(ans) if isinstance(ans, str) else ans)
            try:
                p = rows_of([list(r.values()) for r in conn.run_query(q, timeout=60)])
                cache[q] = 1.0 if (not p and not g) else 0.0 if (not p or not g) else \
                    float(result_eq(g, p, order_matters="order by" in x["gold_cypher"].lower()))
            except Exception:  # noqa: BLE001
                cache[q] = 0.0
        return cache[q]

    out, per = {}, {r["qid"]: {} for r in recs}
    for name, onto, allowed in configs:
        tot = changed = rescued = broken = 0
        for r in recs:
            x, c0 = gold[r["qid"]], r["candidates"][0]
            q0, before = c0["cypher"], c0["ex"]
            q, codes = verify_only(q0, r["question"], onto, allowed) if allowed else (q0, [])
            after = ex(q, x) if q != q0 else before
            tot += after
            per[r["qid"]][name] = after
            if q != q0:
                changed += 1
                rescued += before == 0 and after == 1
                broken += before == 1 and after == 0
                if before == 1 and after == 0:
                    per[r["qid"]].setdefault("broken_by", {})[name] = {"codes": codes, "before": q0, "after": q}
        out[name] = {"EX": round(100 * tot / len(recs), 2), "changed": changed, "rescued": rescued, "broken": broken}
        print(a.graph, a.name, name, out[name], flush=True)
    d = ROOT / "results/cypherbench/ablation"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.name}_{a.graph}.json").write_text(json.dumps({"n": len(recs), **out}, indent=1))
    with open(d / f"{a.name}_{a.graph}_per_question.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps({"qid": r["qid"], "question": r["question"], "gold": gold[r["qid"]]["gold_cypher"],
                                **per[r["qid"]]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
