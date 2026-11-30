"""Sinh kế hoạch suy luận theo ontology cho một câu Cypher (bước 1 của phương án chưng cất có kế hoạch).

Cách làm giống Struct-SQL (Thaker & Bresler, PMLR 318, 2026): Student viết một kế hoạch có cấu trúc rồi mới viết câu
truy vấn. Khác ở NỘI DUNG kế hoạch: thay vì các bước thực thi, kế hoạch nêu các dữ kiện ontology mà câu truy vấn phải
tuân theo, ứng với các ràng buộc của bộ kiểm (src/ontology/verifier.py):
  C1 chiều/kiểu (rdfs:domain, rdfs:range)  -> dòng quan hệ: chiều theo ontology
  C2 tồn tại (sh:closed)                    -> chỉ dùng nhãn, quan hệ, thuộc tính có trong ontology
  C3 thời gian                              -> thuộc tính khoảng hiệu lực / thời điểm, ý định thời gian của câu hỏi
  C4 tham gia không bắt buộc                -> bắt buộc hay tùy chọn (tỷ lệ thực thể có quan hệ)
  C5 bản số                                 -> một hay nhiều; có cần loại trùng không
Kế hoạch được sinh TẤT ĐỊNH từ câu Cypher (của Teacher) và ontology, không gọi thêm mô hình.

Ba chế độ, dùng cho các nhánh so sánh:
  onto    : kế hoạch có dữ kiện ontology (nhánh S-onto-plan)
  plain   : kế hoạch chỉ liệt kê mẫu quan hệ, cách lọc, cách trả về; không có dữ kiện ontology (nhánh S-plan)
  placebo : như onto nhưng dữ kiện ontology bị xáo giữa các quan hệ (Ontology(placebo=True); nhánh S-placebo-plan)
Thẻ ontology (ontology_card) đưa vào prompt cả lúc train và lúc chạy, vì C3-C5 không có trong schema của prompt gốc.

Chạy thử:
  .venv-cb/bin/python src/onto_plan.py --n 20 [--seed 0] [--mode onto|plain|placebo|all]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ontology.verifier import AGG, NODE, STR, YEAR, Ontology, _final_return, mask_strings, parse, time_intent  # noqa: E402


def _pct(x):
    return "<1%" if 0 < x < 0.005 else f"{round(100 * x)}%"


def rel_facts(r):
    """Dữ kiện ontology của một quan hệ, dạng ngắn (dùng chung cho thẻ và kế hoạch)."""
    s, o = r.subj, r.obj
    out = []
    if r.interval:
        out.append("valid-time " + "/".join(r.interval))
    elif r.event_time:
        out.append("event-time " + "/".join(r.event_time))
    else:
        out.append("no time")
    out.append(f"every {s} has it" if r.mandatory_subj else f"optional for {s} ({_pct(r.subj_part)} have it)")
    out.append(f"each {s} -> {'one' if r.obj_card == 'one' else 'many'} {o}")
    out.append(f"each {o} <- {'one' if r.subj_card == 'one' else 'many'} {s}")
    return "; ".join(out)


def ontology_card(onto):
    """Thẻ ontology của đồ thị: mỗi quan hệ một dòng (chiều theo domain/range + dữ kiện C3-C5)."""
    lines = [f"Ontology facts ({onto.graph}):"]
    for r in sorted(onto.rels.values(), key=lambda r: (r.label, r.subj, r.obj)):
        lines.append(f"- (:{r.subj})-[:{r.label}]->(:{r.obj}): {rel_facts(r)}")
    return "\n".join(lines)


def _resolve(h, t, onto):
    """Các bộ ba ontology ứng với một hop, kèm ghi chú cách viết so với chiều của ontology.
    Nút không có nhãn (vd. (art) nối với Painting và Sculpture) cho nhiều bộ ba: liệt kê tất cả."""
    o = h.oriented()
    a, b = h.a_lab, h.b_lab
    if o and onto.get(o[0], t, o[1]):
        return [onto.get(o[0], t, o[1])], "as ontology"
    if o and onto.get(o[1], t, o[0]):
        return [onto.get(o[1], t, o[0])], "REVERSED vs ontology"
    if a and b:
        for x, y in ((a, b), (b, a)):
            if onto.get(x, t, y):
                return [onto.get(x, t, y)], "undirected"
        return [], "not in ontology"

    def fits(r, s, ob):
        return (s is None or r.subj == s) and (ob is None or r.obj == ob)
    rels = [r for r in onto.rels.values() if r.label == t]
    if o:
        fwd = [r for r in rels if fits(r, *o)]
        if fwd:
            return fwd, "as ontology" + (", unlabeled end" if len(fwd) > 1 or None in o else "")
        rev = [r for r in rels if fits(r, o[1], o[0])]
        return rev, ("REVERSED vs ontology" if rev else "not in ontology")
    both = [r for r in rels if fits(r, a, b) or fits(r, b, a)]
    return both, ("undirected" if both else "not in ontology")


def entities_line(cypher, var_label):
    """Nhãn nút và giá trị cố định dùng trong câu (chép nguyên văn), để Student neo đúng nhãn và tên thực thể."""
    m_q = mask_strings(cypher)
    out, seen = [], set()
    for m in NODE.finditer(m_q):
        v, lab, props = m.group("nv"), m.group("nl") or var_label.get(m.group("nv")), m.group("nm")
        if not lab:
            continue
        txt = lab + (" " + cypher[m.start("nm"):m.end("nm")] if props else "")
        if txt not in seen:
            seen.add(txt)
            out.append(txt)
    for m in re.finditer(r"\b([A-Za-z_]\w*)\.(\w+)\s*(=|IN)\s*('(?:[^']*)'|\[[^\]]*\])", m_q):
        v, prop, op = m.group(1), m.group(2), m.group(3)
        lab = var_label.get(v)
        if lab:
            val = cypher[m.start(4):m.end(4)]
            out.append(f"{lab}.{prop} {op} {val}")
    labels_only = [x for x in out if " " not in x and "." not in x]
    anchored = [x for x in out if x not in labels_only]
    return "; ".join(anchored + [x for x in labels_only if not any(a.startswith(x + " ") or a.startswith(x + ".") for a in anchored)])


def _question_years(question, cypher):
    """Năm trong câu hỏi mà KHÔNG nằm trong tên riêng (chuỗi hằng của câu truy vấn)."""
    lits = " ".join(STR.findall(cypher))
    return [y for y in YEAR.findall(question) if y not in lits]


def make_plan(cypher, question, onto, mode="onto"):
    """Kế hoạch nhiều dòng cho câu `cypher`. `onto` là Ontology thật (onto, plain) hoặc Ontology(placebo=True)."""
    hops, var_label, m_q = parse(cypher)
    lines, seen = [], set()
    # 1. Mẫu quan hệ (C1, C2, C4, C5)
    for h in hops:
        if h.clause not in ("MATCH", "OPTIONAL MATCH", "WHERE", "WITH", "RETURN") or not h.rel_types:
            continue
        for t in h.rel_types:
            rs, how = _resolve(h, t, onto)
            for r in (rs or [None]):
                opt = " [OPTIONAL MATCH]" if h.clause == "OPTIONAL MATCH" else ""
                key = ((r.subj, t, r.obj) if r else (h.a_lab, t, h.b_lab)) + (opt,)
                if key in seen:
                    continue
                seen.add(key)
                if r is None:
                    lines.append(f"- [:{t}] between {h.a_lab or '?'} and {h.b_lab or '?'}: not in ontology{opt}")
                elif mode == "plain":
                    lines.append(f"- (:{r.subj})-[:{t}]->(:{r.obj}){opt}")
                else:
                    lines.append(f"- (:{r.subj})-[:{t}]->(:{r.obj}), written {how}: {rel_facts(r)}{opt}")
    plan = ["Plan:", "Entities: " + (entities_line(cypher, var_label) or "none"), "Relations:"] + (
        lines or ["- none (single entity type)"])
    # C4: quyết định OPTIONAL MATCH, nêu rõ (kế hoạch v2, 30/11/2026)
    opts = []
    for h in hops:
        if h.clause != "OPTIONAL MATCH":
            continue
        for t in h.rel_types:
            rs, _ = _resolve(h, t, onto)
            for r in rs:
                g = r.subj if (h.a_lab == r.subj and h.a_var) else r.obj
                part = r.subj_part if g == r.subj else r.obj_part
                item = f"(:{r.subj})-[:{t}]->(:{r.obj})" + ("" if mode == "plain" else
                                                            f", keep every {g} (only {_pct(part)} of {g} have it)")
                if item not in opts:
                    opts.append(item)
    plan.append("Optional: " + ("OPTIONAL MATCH " + "; ".join(opts) if opts else "none"))
    # 2. Thời gian (C3): ý định của câu hỏi và điều kiện lọc mà câu truy vấn dùng (giữ nguyên AND/OR của WHERE)
    ti = time_intent(question)
    if ti == "year" and not _question_years(question, cypher):
        q_wo = YEAR.sub("", question)
        ti = time_intent(q_wo)
    intent = {"year": "a specific year", "current": "current state", "any": "any time (no filter)"}.get(
        ti, "no time condition")
    TIME = r"\b[A-Za-z_]\w*\.(?:start_\w+|end_\w+|\w*year\w*|\w*date\w*)\b"
    wheres = []
    for m in re.finditer(r"\bWHERE\b(.*?)(?=\b(?:OPTIONAL\s+MATCH|MATCH|WITH|RETURN|UNION|ORDER\s+BY)\b|$)", m_q, re.I | re.S):
        if re.search(TIME, m.group(1), re.I):
            wheres.append(re.sub(r"\s+", " ", cypher[m.start(1):m.end(1)]).strip())
    if mode != "plain":
        plan.append(f"Time: question asks {intent}; " + ("filter " + " | ".join(wheres) if wheres else "no time filter"))
    elif wheres:
        plan.append("Filter: " + " | ".join(wheres))
    # 3. Loại trùng (C5) và kiểu trả về
    body = _final_return(m_q) or ""
    if re.match(r"\s*DISTINCT\b", body, re.I):
        dd = "RETURN DISTINCT"
    elif re.search(r"\bWITH\s+DISTINCT\b", m_q, re.I):
        dd = "WITH DISTINCT before RETURN"
    elif AGG.search(body):
        dd = "aggregation"
    elif re.search(r"\bUNION\b(?!\s+ALL)", m_q, re.I):
        dd = "UNION"
    else:
        dd = "none needed"
    agg = sorted({m.group(1).lower() for m in AGG.finditer(body)})
    if mode != "plain":
        plan.append(f"Duplicates: {dd}")
    plan.append("Return: " + (", ".join(agg) if agg else "values") + (" ordered" if re.search(r"\bORDER\s+BY\b", m_q, re.I) else ""))
    return "\n".join(plan)


def load_examples(n, seed):
    """n câu train mà greedy của Teacher đúng, chia đều 3 đồ thị train, ưu tiên đủ dạng (thời gian, OPTIONAL, gộp)."""
    rng = random.Random(seed)
    src = ROOT / "results/cypherbench/teacher/gemma-4-31b-it/train_exec"
    picks = []
    for g in ["art", "biology", "soccer"]:
        rows = [r for r in map(json.loads, open(src / f"{g}.jsonl")) if r["candidates"][0]["ex"] == 1]
        rng.shuffle(rows)
        k = n // 3 + (1 if len(picks) + n // 3 < n and g == "soccer" else 0)
        buckets = {"time": [], "optional": [], "agg": [], "other": []}
        for r in rows:
            q = r["candidates"][0]["cypher"]
            b = ("optional" if "OPTIONAL" in q.upper() else "time" if re.search(r"start_|end_|year", q)
                 else "agg" if AGG.search(q) else "other")
            buckets[b].append(r)
        chosen = []
        while len(chosen) < k and any(buckets.values()):
            for b in buckets.values():
                if b and len(chosen) < k:
                    chosen.append(b.pop())
        picks += chosen
    return picks[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="all", choices=["onto", "plain", "placebo", "all"])
    ap.add_argument("--card", action="store_true", help="in thẻ ontology của từng đồ thị")
    a = ap.parse_args()
    ontos = {}
    for i, r in enumerate(load_examples(a.n, a.seed), 1):
        g = r["graph"]
        if g not in ontos:
            ontos[g] = (Ontology(g), Ontology(g, placebo=True))
            if a.card:
                print(ontology_card(ontos[g][0]), "\n")
        real, plac = ontos[g]
        q = r["candidates"][0]["cypher"]
        print(f"=== {i}. [{g}] {r['question']}")
        for mode in (["onto", "plain", "placebo"] if a.mode == "all" else [a.mode]):
            if a.mode == "all":
                print(f"--- {mode}")
            print(make_plan(q, r["question"], plac if mode == "placebo" else real, mode))
        print("Cypher:", q, "\n")


if __name__ == "__main__":
    main()
