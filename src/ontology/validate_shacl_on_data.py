"""Thẩm định (validation, bài 5.3) SHACL shapes trên mẫu thực thể THẬT lấy từ Neo4j: ontology có nhất quán với
dữ liệu không (tiêu chí consistency của Vrandečić 2009; SHACL kiểm theo thế giới đóng, bài 3.6).

Với mỗi lớp: lấy ngẫu nhiên --sample nút; mỗi nút lấy mọi thuộc tính và tối đa --edges cạnh ra/vào cho mỗi kiểu
quan hệ (đủ để kiểm minCount/maxCount/sh:class). Literal được tạo theo KIỂU THẬT của giá trị trong Neo4j (không
theo schema), nên lệch kiểu giữa schema và dữ liệu sẽ hiện ra. Chạy pyshacl với shapes ở ontology/shacl/<g>.ttl.

Kỳ vọng: 0 vi phạm mức Violation (shape đóng, kiểu dữ liệu, sh:class); số cảnh báo (Warning) của minCount/maxCount
khớp tỷ lệ tham gia đo trên toàn đồ thị (<= 5% vì ngưỡng 95%).
Chạy (Neo4j của đồ thị phải đang bật): .venv-cb/bin/python src/ontology/validate_shacl_on_data.py --graph nba
Ghi: ontology/validation/<g>.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import neo4j
from pyshacl import validate
from rdflib import RDF, Graph, Literal, Namespace, URIRef
from rdflib.namespace import XSD

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cb_common import connector  # noqa: E402

SH = Namespace("http://www.w3.org/ns/shacl#")
META = {"eid", "aliases", "description", "provenance"}


def lit(v):
    if isinstance(v, bool):
        return Literal(v, datatype=XSD.boolean)
    if isinstance(v, int):
        return Literal(v, datatype=XSD.integer)
    if isinstance(v, float):
        return Literal(v, datatype=XSD.double)
    if isinstance(v, neo4j.time.Date):
        return Literal(v.iso_format(), datatype=XSD.date)
    return Literal(str(v), datatype=XSD.string)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--edges", type=int, default=20)
    a = ap.parse_args()
    g = a.graph
    O = Namespace(f"http://text2cypher.local/onto/{g}#")
    D = Namespace(f"http://text2cypher.local/data/{g}/")
    schema = json.loads((ROOT / f"data/cypherbench/raw/graphs/schemas/{g}_schema.json").read_text())
    conn = connector(g)
    data = Graph()
    sampled = Counter()
    out_types, in_types = {}, {}
    for e in schema["entities"]:
        out_types[e["label"]] = sorted({r["label"] for r in schema["relations"] if r["subj_label"] == e["label"]})
        in_types[e["label"]] = sorted({r["label"] for r in schema["relations"] if r["obj_label"] == e["label"]})

    def node(eid, labels):
        n = D[str(eid)]
        for lab in labels:
            data.add((n, RDF.type, O[lab]))
        return n

    for e in schema["entities"]:
        lab = e["label"]
        # Lấy mẫu kiểu Bernoulli (rand() < p) để không phải sắp xếp cả lớp: biology có hàng triệu nút Taxon
        total = conn.run_query(f"MATCH (n:`{lab}`) RETURN count(n) AS c")[0]["c"]
        p = min(1.0, 3.0 * a.sample / max(total, 1))
        rows = conn.run_query(
            f"MATCH (n:`{lab}`) WHERE rand() < $p WITH n LIMIT $k RETURN elementId(n) AS id, labels(n) AS labs, "
            "properties(n) AS props", k=a.sample, p=p)
        sampled[lab] = len(rows)
        for r in rows:
            n = node(r["id"], r["labs"])
            for k, v in r["props"].items():
                if k in META or v is None:
                    continue
                for x in (v if isinstance(v, list) else [v]):
                    data.add((n, O[k], lit(x)))
            # Từng kiểu quan hệ của lớp (theo schema), có LIMIT: tránh gom hết cạnh của nút bậc rất lớn (biology)
            for rt in out_types[lab]:
                for x in conn.run_query(f"MATCH (n)-[:`{rt}`]->(m) WHERE elementId(n) = $id "
                                        "RETURN elementId(m) AS id, labels(m) AS labs LIMIT $k", id=r["id"], k=a.edges):
                    data.add((n, O[rt], node(x["id"], x["labs"])))
            # Kiểu quan hệ ra KHÔNG có trong schema (để shape đóng C2 bắt được); DISTINCT chỉ giữ vài kiểu
            for x in conn.run_query("MATCH (n)-[e]->() WHERE elementId(n) = $id RETURN DISTINCT type(e) AS t",
                                    id=r["id"]):
                if x["t"] not in out_types[lab]:
                    data.add((n, O[x["t"]], D["unknown_target"]))
            for rt in in_types[lab]:
                for x in conn.run_query(f"MATCH (n)<-[:`{rt}`]-(m) WHERE elementId(n) = $id "
                                        "RETURN elementId(m) AS id, labels(m) AS labs LIMIT $k", id=r["id"], k=a.edges):
                    data.add((node(x["id"], x["labs"]), O[rt], n))
    shapes = Graph().parse(ROOT / f"ontology/shacl/{g}.ttl")
    # Chỉ kiểm các nút được lấy mẫu: nút láng giềng chỉ có rdf:type nên sẽ thiếu thuộc tính bắt buộc giả.
    focus = {s for s in data.subjects(RDF.type, None)}
    _, report, _ = validate(data, shacl_graph=shapes, allow_warnings=True)
    res = Counter()
    examples = {}
    sampled_nodes = set()
    q = """PREFIX sh: <http://www.w3.org/ns/shacl#>
    SELECT ?focus ?sev ?comp ?path ?msg WHERE { ?r a sh:ValidationResult ; sh:focusNode ?focus ;
      sh:resultSeverity ?sev ; sh:sourceConstraintComponent ?comp . OPTIONAL { ?r sh:resultPath ?path }
      OPTIONAL { ?r sh:resultMessage ?msg } }"""
    # nút mẫu = nút có ít nhất một thuộc tính dữ liệu (láng giềng chỉ mang rdf:type và cạnh)
    for s in focus:
        if any(p not in (RDF.type,) and isinstance(o, Literal) for p, o in data.predicate_objects(s)):
            sampled_nodes.add(s)
    for f, sev, comp, path, msg in report.query(q):
        if f not in sampled_nodes:
            continue
        key = f"{str(sev).split('#')[-1]}|{str(comp).split('#')[-1]}|{path and str(path).split('#')[-1]}"
        res[key] += 1
        examples.setdefault(key, str(msg)[:200] if msg else "")
    n_viol = sum(v for k, v in res.items() if k.startswith("Violation"))
    out = {"graph": g, "sampled_per_class": dict(sampled), "sampled_nodes": len(sampled_nodes),
           "triples": len(data), "violations": n_viol, "by_kind": dict(res.most_common()), "examples": examples}
    p = ROOT / "ontology/validation"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{g}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ["graph", "sampled_nodes", "triples", "violations", "by_kind"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
