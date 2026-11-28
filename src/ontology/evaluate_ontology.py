"""Đánh giá ontology theo bài 5.3 của khóa Knowledge Graphs (openHPI 2023; tiêu chí của Vrandečić 2009) và
hoàn thiện các sản phẩm của Ontology Development 101 (bài 5.2) còn thiếu. Không cần Neo4j.

Sản phẩm:
  ontology/competency_questions.json : câu hỏi năng lực (bước 1) dưới dạng truy vấn SPARQL trên OWL + SHACL,
                                       và kết quả kiểm ĐỘ ĐẦY ĐỦ (completeness): mỗi câu trả lời được cho bao
                                       nhiêu phần tử của schema.
  ontology/terminology.json          : bảng thuật ngữ (bước 3): lớp, quan hệ, thuộc tính, kèm nghĩa Wikidata.
  ontology/wikidata_alignment.json   : căn chỉnh quan hệ CypherBench với thuộc tính Wikidata (bước 2, bài 5.4):
                                       tương ứng <e1, e2, r, n>, n = tỷ lệ cạnh mẫu khớp.
  ontology/accuracy_teacher.json     : ĐỘ CHÍNH XÁC (accuracy) của 6 luật C1-C4 trên lỗi THẬT của Teacher
                                       (Gemma 4 31B, test): độ chính xác khi báo và số câu sai bắt được.
Chạy: .venv-cb/bin/python src/ontology/evaluate_ontology.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import Graph

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ontology.verifier import Ontology, detect  # noqa: E402

ONTO = ROOT / "ontology"
SCHEMAS = ROOT / "data/cypherbench/raw/graphs/schemas"
GRAPHS = ["art", "biology", "company", "fictional_character", "flight_accident", "geography", "movie", "nba",
          "politics", "soccer", "terrorist_attack"]
KEEP = {"S_DIRECTION", "S_ENDPOINT", "S_UNKNOWN", "S_REL_TYPE", "O_TIME_EQ", "O_TIME_OPEN", "O_TIME_CURRENT",
        "O_OPTIONAL"}
CONSTRAINT = {"S_DIRECTION": "C1", "S_ENDPOINT": "C1", "S_UNKNOWN": "C2", "S_REL_TYPE": "C2",
              "O_TIME_EQ": "C3", "O_TIME_OPEN": "C3", "O_TIME_CURRENT": "C3", "O_OPTIONAL": "C4"}
PFX = """PREFIX owl: <http://www.w3.org/2002/07/owl#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX sh: <http://www.w3.org/ns/shacl#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX t2c: <http://text2cypher.local/vocab#> """

# Câu hỏi năng lực: lấy theo các nhóm câu hỏi của CypherBench mà mô hình hay sai (BAO_CAO.md mục 1.6, 3.2).
# "per": phần tử schema mà câu hỏi phải trả lời được (rel = mỗi quan hệ, rel_temporal = quan hệ có thuộc tính
# thời gian trong schema, class = mỗi lớp). "sparql" trả về các phần tử trả lời được.
CQS = [
    {"id": "CQ1", "question": "Quan hệ R nối lớp nào với lớp nào, theo chiều nào?", "constraint": "C1",
     "cypherbench": "mọi mẫu MATCH có cạnh", "per": "rel",
     "sparql": "SELECT DISTINCT ?l WHERE { ?p a owl:ObjectProperty ; rdfs:label ?l ; rdfs:domain ?d ; rdfs:range ?r }"},
    {"id": "CQ2", "question": "Lớp A có những thuộc tính và quan hệ hợp lệ nào?", "constraint": "C2",
     "cypherbench": "mọi câu hỏi", "per": "class", "graph": "shacl",
     "sparql": "SELECT DISTINCT ?c WHERE { ?s sh:targetClass ?c ; sh:closed true ; sh:property ?x }"},
    {"id": "CQ3", "question": "Quan hệ R có khoảng hiệu lực không, bằng thuộc tính nào?", "constraint": "C3",
     "cypherbench": "special_time-sensitive", "per": "rel_temporal",
     "sparql": "SELECT DISTINCT ?l WHERE { ?p rdfs:label ?l . { ?p t2c:intervalStart ?s ; t2c:intervalEnd ?e } "
               "UNION { ?p t2c:eventTime ?t } }"},
    {"id": "CQ4", "question": "Thực thể lớp A có thể không có quan hệ R không (bắt buộc hay tùy chọn)?",
     "constraint": "C4", "cypherbench": "special_optional-match", "per": "rel",
     "sparql": "SELECT DISTINCT ?l WHERE { ?p rdfs:label ?l ; t2c:factSource ?f . ?f t2c:subjParticipation ?a }"},
    {"id": "CQ5", "question": "Một thực thể lớp A có một hay nhiều láng giềng qua R (bản số)?",
     "constraint": "bản số", "cypherbench": "special_three-node-groupby, DISTINCT", "per": "rel",
     "sparql": "SELECT DISTINCT ?l WHERE { ?p rdfs:label ?l ; t2c:factSource ?f . ?f t2c:objsPerSubjFracOne ?a }"},
    {"id": "CQ6", "question": "Quan hệ R có đối xứng không?", "constraint": "chiều", "cypherbench":
     "basic_(n)-(m0) với hai đầu cùng lớp", "per": "rel_symmetric",
     "sparql": "SELECT DISTINCT ?l WHERE { ?p a owl:SymmetricProperty ; rdfs:label ?l }"},
    {"id": "CQ7", "question": "Quan hệ R tương ứng thuộc tính Wikidata nào, nghĩa là gì?", "constraint":
     "nghĩa", "cypherbench": "hiểu câu hỏi", "per": "rel",
     "sparql": "SELECT DISTINCT ?l WHERE { ?p a owl:ObjectProperty ; rdfs:label ?l ; skos:closeMatch ?w }"},
]


def expected(g, per, schema, card):
    rels = {r["label"] for r in schema["relations"]}
    if per == "rel":
        return rels
    if per == "class":
        return {e["label"] for e in schema["entities"]}
    if per == "rel_temporal":
        return {r["label"] for r in schema["relations"]
                if any(p.startswith(("start", "end")) or p in ("year", "date", "point_in_time")
                       for p in r.get("properties", {}))}
    if per == "rel_symmetric":
        return {t["label"] for t in card["relations"] if t["inferred"]["symmetric"]}


def competency():
    out = {"questions": [{k: v for k, v in q.items() if k != "per"} for q in CQS], "by_graph": {}}
    tot = defaultdict(lambda: [0, 0])
    for g in GRAPHS:
        schema = json.loads((SCHEMAS / f"{g}_schema.json").read_text())
        card = json.loads((ONTO / f"{g}.json").read_text())
        owl, shacl = Graph().parse(ONTO / f"owl/{g}.ttl"), Graph().parse(ONTO / f"shacl/{g}.ttl")
        res = {}
        for q in CQS:
            G = shacl if q.get("graph") == "shacl" else owl
            got = {str(r[0]).split("#")[-1] for r in G.query(PFX + q["sparql"])}
            exp = expected(g, q["per"], schema, card)
            ans = len(exp & got)
            res[q["id"]] = {"expected": len(exp), "answered": ans, "missing": sorted(exp - got)}
            tot[q["id"]][0] += len(exp)
            tot[q["id"]][1] += ans
        out["by_graph"][g] = res
    out["total"] = {k: {"expected": e, "answered": a, "pct": round(100 * a / e, 1) if e else None}
                    for k, (e, a) in tot.items()}
    return out


def terminology_and_alignment():
    terms, align = [], []
    for g in GRAPHS:
        schema = json.loads((SCHEMAS / f"{g}_schema.json").read_text())
        card = json.loads((ONTO / f"{g}.json").read_text())
        ents = {e["label"]: e for e in card["entities"]}
        for e in schema["entities"]:
            wc = (ents.get(e["label"], {}).get("wikidata_classes") or [{}])[0]
            terms.append({"graph": g, "term": e["label"], "kind": "class", "instances": ents.get(e["label"], {}).get("count"),
                          "wikidata": wc.get("qid"), "wikidata_label": wc.get("label"),
                          "wikidata_support": wc.get("support"), "description": wc.get("description")})
            for p, t in e["properties"].items():
                terms.append({"graph": g, "term": f"{e['label']}.{p}", "kind": "datatype_property", "type": t})
        for t in card["relations"]:
            inf = t["inferred"]
            terms.append({"graph": g, "term": f"({t['subj_label']})-[:{t['label']}]->({t['obj_label']})",
                          "kind": "object_property", "edges": t["n_edges"], "wikidata": inf.get("wikidata_pid"),
                          "wikidata_label": inf.get("reading"), "description": inf.get("meaning")})
            cands = t["wikidata"]["candidates"] if t.get("wikidata") else []
            best = cands[0] if cands else None
            align.append({"graph": g, "e1": f"{t['subj_label']}-{t['label']}->{t['obj_label']}",
                          "e2": best and f"wd:{best['pid']} ({best['label']})",
                          "r": best and ("=" if best["direction"] == "forward" else "inverse"),
                          "n": best and best["support"], "n_sample_edges": t["wikidata"]["n_sample_edges"]
                          if t.get("wikidata") else 0,
                          "chosen_pid": inf.get("wikidata_pid"),
                          "wikidata_constraints": best and {k: best.get(k) for k in
                                                            ["symmetric", "single_value", "inverse_property"]}})
    return terms, align


def accuracy_teacher(pred_dir):
    rows = [json.loads(l) for f in sorted(Path(pred_dir, "scored").glob("*.jsonl")) for l in open(f)]
    ontos = {}
    per_rule = defaultdict(lambda: Counter())
    flagged_any = Counter()
    for r in rows:
        o = ontos.setdefault(r["graph"], Ontology(r["graph"]))
        codes = {i.code for i in detect(r["pred_cypher"], r["question"], o)} & KEEP
        wrong = r["execution_accuracy"] == 0
        for c in {CONSTRAINT[c] for c in codes}:
            per_rule[c]["flagged"] += 1
            per_rule[c]["flagged_wrong"] += wrong
        flagged_any["flagged"] += bool(codes)
        flagged_any["flagged_wrong"] += bool(codes) and wrong
        flagged_any["wrong"] += wrong
    res = {c: {**v, "precision": round(100 * v["flagged_wrong"] / v["flagged"], 1)} for c, v in sorted(per_rule.items())}
    res["any"] = {**flagged_any, "precision": round(100 * flagged_any["flagged_wrong"] / max(flagged_any["flagged"], 1), 1),
                  "share_of_wrong_caught": round(100 * flagged_any["flagged_wrong"] / flagged_any["wrong"], 1)}
    return {"pred_dir": str(Path(pred_dir).relative_to(ROOT)), "n": len(rows), "by_constraint": res}


def main():
    cq = competency()
    (ONTO / "competency_questions.json").write_text(json.dumps(cq, indent=1, ensure_ascii=False))
    print("Độ đầy đủ:", json.dumps(cq["total"], ensure_ascii=False))
    terms, align = terminology_and_alignment()
    (ONTO / "terminology.json").write_text(json.dumps(terms, indent=1, ensure_ascii=False))
    (ONTO / "wikidata_alignment.json").write_text(json.dumps(align, indent=1, ensure_ascii=False))
    n_al = sum(1 for a in align if a["n"] is not None and a["n"] >= 0.5)
    print(f"Thuật ngữ: {len(terms)} mục; căn chỉnh Wikidata: {n_al}/{len(align)} quan hệ có n >= 0,5")
    acc = accuracy_teacher(ROOT / "results/cypherbench/teacher/gemma-4-31b-it/test")
    (ONTO / "accuracy_teacher.json").write_text(json.dumps(acc, indent=1, ensure_ascii=False))
    print("Độ chính xác trên lỗi Teacher:", json.dumps(acc["by_constraint"], ensure_ascii=False))


if __name__ == "__main__":
    main()
