"""Cặp DPO theo ontology (chặng train của khung chưng cất), không cần gold, không cần GPU.

Câu tốt  = câu đích của S-exec (câu Teacher đã chọn theo đa số và sửa bằng ontology; data/sft/exec/train.jsonl).
Câu xấu  = câu tốt bị sửa TỐI THIỂU để vi phạm đúng MỘT ràng buộc ontology (Smaller Models, Better Rejects,
           arXiv 2609.38987: câu xấu gần câu tốt cho tín hiệu rõ hơn; Yang và cộng sự IPM 2026 dùng câu đảo chiều):
  C1  đảo chiều một quan hệ không đối xứng                 -> bộ kiểm phải báo S_DIRECTION
  C3  bỏ "OR end IS NULL" của lọc khoảng thời gian          -> bộ kiểm phải báo O_TIME_OPEN
  C4  OPTIONAL MATCH -> MATCH                                -> bộ kiểm phải báo O_OPTIONAL
  C5  bỏ WITH DISTINCT / RETURN DISTINCT                     -> bộ kiểm phải báo O_CARDINALITY
Chỉ giữ cặp khi bộ kiểm báo đúng mã ở câu xấu và KHÔNG báo mã đó ở câu tốt.
Mỗi câu hỏi tối đa 1 cặp, ưu tiên ràng buộc hiếm (C3 > C4 > C5 > C1); giới hạn tổng --max_pairs.

Chạy:  .venv-cb/bin/python src/build_dpo_data.py [--max_pairs 4000]
Ghi:   data/dpo/train.jsonl ({qid, graph, constraint, user, chosen, rejected}), data/dpo/stats.json
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ontology.verifier import Ontology, detect, mask_strings, parse  # noqa: E402

CODE = {"C1": "S_DIRECTION", "C3": "O_TIME_OPEN", "C4": "O_OPTIONAL", "C5": "O_CARDINALITY"}


def corrupt_c1(q, onto):
    hops, _, _ = parse(q)
    for h in hops:
        o = h.oriented()
        if not o or not all(o) or h.star:
            continue
        for t in h.rel_types:
            if onto.get(o[0], t, o[1]) and not onto.get(o[1], t, o[0]):
                s, e = h.rel_span
                rel = q[s:e]
                if rel.startswith("<-") and rel.endswith("-") and not rel.endswith("->"):
                    new = "-" + rel[2:] + ">"            # <-[:R]-  ->  -[:R]->
                elif rel.startswith("-") and rel.endswith("->"):  # -[:R]->  ->  <-[:R]-
                    new = "<-" + rel[1:-2] + "-"
                else:
                    continue
                return q[:s] + new + q[e:]
    return None


def corrupt_c3(q, onto):
    m_q = mask_strings(q)
    m = re.search(r"\(\s*(\w+)\.(end_\w+)\s*>=?\s*(\w+)\s+OR\s+\1\.\2\s+IS\s+NULL\s*\)", m_q, re.I)
    if not m:
        return None
    return q[:m.start()] + f"{m.group(1)}.{m.group(2)} >= {m.group(3)}" + q[m.end():]


def corrupt_c4(q, onto):
    m = re.search(r"\bOPTIONAL\s+MATCH\b", mask_strings(q), re.I)
    return q[:m.start()] + "MATCH" + q[m.end():] if m else None


def corrupt_c5(q, onto):
    m_q = mask_strings(q)
    m = re.search(r"\bWITH\s+DISTINCT\s+[\w\s,]+?\s+(?=RETURN\b)", m_q, re.I)
    if m:
        return re.sub(r"\s{2,}", " ", q[:m.start()] + q[m.end():])
    m = re.search(r"\bRETURN\s+DISTINCT\b", m_q, re.I)
    if m:
        return q[:m.start()] + "RETURN" + q[m.end():]
    return None


CORRUPT = {"C3": corrupt_c3, "C4": corrupt_c4, "C5": corrupt_c5, "C1": corrupt_c1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_pairs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "data/sft/exec/train.jsonl")]
    qs = {x["qid"]: x["nl_question"] for x in json.load(open(ROOT / "data/cypherbench/raw/train.json"))}
    ontos, pairs, st = {}, [], Counter()
    for r in rows:
        onto = ontos.setdefault(r["graph"], Ontology(r["graph"]))
        q, question = r["assistant"], qs[r["qid"]]
        base = {i.code for i in detect(q, question, onto)}
        for c in ("C3", "C4", "C5", "C1"):
            try:
                bad = CORRUPT[c](q, onto)
            except Exception:  # noqa: BLE001
                bad = None
            if not bad or bad == q:
                continue
            st[f"{c}_tried"] += 1
            codes = {i.code for i in detect(bad, question, onto)}
            if CODE[c] in codes and CODE[c] not in base:
                pairs.append({"qid": r["qid"], "graph": r["graph"], "constraint": c, "user": r["user"],
                              "chosen": q, "rejected": bad})
                st[f"{c}_kept"] += 1
                break
    rng = random.Random(a.seed)
    rng.shuffle(pairs)
    # giữ mọi cặp C3, C4, C5 (hiếm); phần còn lại là C1 cho đủ max_pairs
    rare = [p for p in pairs if p["constraint"] != "C1"]
    c1 = [p for p in pairs if p["constraint"] == "C1"]
    keep = rare + c1[: max(0, a.max_pairs - len(rare))]
    rng.shuffle(keep)
    d = ROOT / "data/dpo"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "train.jsonl", "w") as f:
        for p in keep:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {"examples": len(rows), **st, "pairs_all": len(pairs), "pairs_kept": len(keep),
             "kept_by_constraint": dict(Counter(p["constraint"] for p in keep))}
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
