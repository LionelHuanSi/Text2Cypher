"""Xuất ontology của mỗi đồ thị CypherBench ra OWL 2 (Turtle) và SHACL (Turtle), theo quy trình của khóa
Knowledge Graphs (openHPI 2023, bài 5.2 Ontology Development 101; bài 3.6 SHACL; bài 4.3-4.5 OWL; Excursion 1, 4).

Không xây từ đầu (bước 2 "xem xét tái sử dụng" của Ontology Development 101). Ba nguồn có sẵn:
  schema     : schema CypherBench (data/cypherbench/raw/graphs/schemas/<g>_schema.json)  -> lớp, thuộc tính, domain/range
  graph_info : chú thích tay của tác giả CypherBench (references/cypherbench/graph_info.json) -> bắt buộc, bản số,
               đối xứng, có thời gian
  data       : thống kê trên chính đồ thị Neo4j (ontology/<g>.json, do src/ontology/builder.py sinh) -> sửa nguồn tay
               khi lệch (học ontology từ dữ liệu, bài 5.4)
Quy tắc chọn: C1, C2 lấy từ schema; C3, C4, bản số, đối xứng lấy từ dữ liệu khi có, nếu không thì từ graph_info.
Mọi chỗ hai nguồn lệch được ghi trong ontology/alignment/<g>.json.

Ánh xạ sang 4 ràng buộc kiểm câu Cypher (BAO_CAO.md mục 3.4):
  C1 chiều, kiểu   : owl:ObjectProperty + rdfs:domain/rdfs:range; SHACL sh:class trên đường đi của quan hệ
  C2 tồn tại       : SHACL sh:closed true (chỉ các thuộc tính và quan hệ khai báo mới hợp lệ)
  C3 thời gian     : annotation t2c:intervalStart / t2c:intervalEnd / t2c:eventTime trên quan hệ (giống qualifier
                     P580/P582 của Wikidata); luật "đúng tại năm Y" nằm ngoài OWL (bài 5.1) -> thực thi trong verifier
  C4 bắt buộc      : SHACL sh:qualifiedMinCount 1 trên từng cặp lớp (mức sh:Warning vì ngưỡng 95%, không phải 100%)
  Bản số           : SHACL sh:qualifiedMaxCount 1 (mức sh:Warning), chỉ khi >= 95% đỉnh có đúng 1 láng giềng

Chạy: .venv-cb/bin/python src/ontology/export_owl_shacl.py [--graphs art biology ...]
Ghi : ontology/owl/<g>.ttl, ontology/shacl/<g>.ttl, ontology/alignment/<g>.json, ontology/owl_shacl_summary.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "data/cypherbench/raw/graphs/schemas"
GRAPH_INFO = ROOT / "references/cypherbench/graph_info.json"
CARDS = ROOT / "ontology"
SH = Namespace("http://www.w3.org/ns/shacl#")
WD = Namespace("http://www.wikidata.org/entity/")
T2C = Namespace("http://text2cypher.local/vocab#")   # từ vựng chú thích riêng của đề tài
META_PROPS = ["eid", "aliases", "description", "provenance"]
DTYPE = {"str": XSD.string, "float": XSD.double, "int": XSD.integer, "date": XSD.date, "bool": XSD.boolean,
         "list[str]": XSD.string, "list[float]": XSD.double, "list[int]": XSD.integer, "list[date]": XSD.date}
GRAPHS = ["art", "biology", "company", "fictional_character", "flight_accident", "geography", "movie", "nba",
          "politics", "soccer", "terrorist_attack"]
WD_CLASS_MIN_SUPPORT = 0.5


def load_sources(g):
    schema = json.loads((SCHEMAS / f"{g}_schema.json").read_text())
    gi = json.loads(GRAPH_INFO.read_text()).get(g, {"relations": []})
    gi_rel = {}
    for r in gi["relations"]:
        for v in r["variants"]:
            lab, s, o = v.split("#")
            gi_rel[(s, lab, o)] = r
    card_path = CARDS / f"{g}.json"
    card = json.loads(card_path.read_text()) if card_path.exists() else None
    card_rel = {(t["subj_label"], t["label"], t["obj_label"]): t for t in card["relations"]} if card else {}
    card_ent = {e["label"]: e for e in card["entities"]} if card else {}
    return schema, gi_rel, card, card_rel, card_ent


def decide(g):
    """Gộp ba nguồn thành bảng dữ kiện cho từng quan hệ (s, R, o); ghi lại chỗ lệch."""
    schema, gi_rel, card, card_rel, card_ent = load_sources(g)
    facts, align = [], []
    for r in schema["relations"]:
        key = (r["subj_label"], r["label"], r["obj_label"])
        gi, cr = gi_rel.get(key), card_rel.get(key)
        inf = cr["inferred"] if cr else None
        f = {"subj": key[0], "rel": key[1], "obj": key[2], "edge_props": r.get("properties", {})}
        pairs = {  # tên dữ kiện -> (giá trị graph_info, giá trị dữ liệu)
            "mandatory_subj": (gi and gi["is_mandatory_subj"], inf and inf["mandatory_subj"]),
            "mandatory_obj": (gi and gi["is_mandatory_obj"], inf and inf["mandatory_obj"]),
            "subj_cardinality": (gi and gi["subj_cardinality"], inf and inf["subj_cardinality"]),
            "obj_cardinality": (gi and gi["obj_cardinality"], inf and inf["obj_cardinality"]),
            "symmetric": (gi and gi["is_symmetric"], inf and inf["symmetric"]),
            "time_sensitive": (gi and gi["is_time_sensitive"], inf and inf["time_sensitive"]),
        }
        for name, (v_gi, v_data) in pairs.items():
            chosen, src = (v_data, "data") if v_data is not None else (v_gi, "graph_info")
            f[name] = chosen
            align.append({"subj": key[0], "rel": key[1], "obj": key[2], "fact": name, "graph_info": v_gi,
                          "data": v_data, "chosen": chosen, "source": src,
                          "agree": None if v_gi is None or v_data is None else v_gi == v_data})
        f["interval"] = sorted(inf.get("interval_properties", [])) if inf else []
        f["event_time"] = list(inf.get("event_time_properties", [])) if inf else []
        if not inf and f["time_sensitive"]:   # chưa có thẻ dữ liệu: lấy start/end theo tên thuộc tính trong schema
            f["interval"] = sorted(p for p in f["edge_props"] if p.startswith(("start", "end")))
        f["stats"] = cr["stats"] if cr else None
        f["wikidata_pid"] = inf.get("wikidata_pid") if inf else None
        f["meaning"] = inf.get("meaning") if inf else None
        facts.append(f)
    return schema, card, card_ent, facts, align


def iri(ns, name):
    return ns[name.replace(" ", "_")]


def build_owl(g, schema, card_ent, facts):
    O = Namespace(f"http://text2cypher.local/onto/{g}#")
    G = Graph()
    for p, n in [("", O), ("owl", OWL), ("rdfs", RDFS), ("xsd", XSD), ("skos", SKOS), ("dct", DCTERMS),
                 ("wd", WD), ("t2c", T2C)]:
        G.bind(p, n)
    onto = URIRef(f"http://text2cypher.local/onto/{g}")
    G.add((onto, RDF.type, OWL.Ontology))
    G.add((onto, RDFS.label, Literal(f"CypherBench {g} application ontology", lang="en")))
    G.add((onto, DCTERMS.source, Literal("CypherBench schema; CypherBench graph_info.json; statistics of the Neo4j graph")))
    for ap in ["intervalStart", "intervalEnd", "eventTime", "subjParticipation", "objParticipation",
               "objsPerSubjFracOne", "subjsPerObjFracOne", "factSource"]:
        G.add((T2C[ap], RDF.type, OWL.AnnotationProperty))
    # Lớp (bước 4) và thuộc tính dữ liệu (bước 5)
    dprops = defaultdict(list)
    for e in schema["entities"]:
        c = iri(O, e["label"])
        G.add((c, RDF.type, OWL.Class))
        G.add((c, RDFS.label, Literal(e["label"])))
        for wc in (card_ent.get(e["label"], {}).get("wikidata_classes") or []):
            if wc.get("support", 0) >= WD_CLASS_MIN_SUPPORT:
                G.add((c, SKOS.closeMatch, WD[wc["qid"]]))
        for p, t in list(e["properties"].items()) + [("name", "str")]:
            dprops[p].append((e["label"], t))
    for p, uses in dprops.items():
        dp = iri(O, p)
        G.add((dp, RDF.type, OWL.DatatypeProperty))
        G.add((dp, RDFS.label, Literal(p)))
        types = {DTYPE.get(t, XSD.string) for _, t in uses}
        if len(types) == 1:
            G.add((dp, RDFS.range, types.pop()))
        doms = sorted({c for c, _ in uses})
        add_domain_or_range(G, dp, RDFS.domain, [iri(O, c) for c in doms])
    # Quan hệ (bước 5) + đặc tính (bước 6)
    by_rel = defaultdict(list)
    for f in facts:
        by_rel[f["rel"]].append(f)
    for rel, fs in by_rel.items():
        op = iri(O, rel)
        G.add((op, RDF.type, OWL.ObjectProperty))
        G.add((op, RDFS.label, Literal(rel)))
        add_domain_or_range(G, op, RDFS.domain, [iri(O, c) for c in sorted({f["subj"] for f in fs})])
        add_domain_or_range(G, op, RDFS.range, [iri(O, c) for c in sorted({f["obj"] for f in fs})])
        if all(f["symmetric"] for f in fs):
            G.add((op, RDF.type, OWL.SymmetricProperty))
        pid = next((f["wikidata_pid"] for f in fs if f["wikidata_pid"]), None)
        if pid:
            G.add((op, SKOS.closeMatch, WD[pid]))
        meaning = next((f["meaning"] for f in fs if f["meaning"]), None)
        if meaning:
            G.add((op, RDFS.comment, Literal(meaning, lang="en")))
        f0 = fs[0]
        if len(f0["interval"]) == 2:
            s, e = sorted(f0["interval"], key=lambda x: (not x.startswith("start"), x))
            G.add((op, T2C.intervalStart, Literal(s)))
            G.add((op, T2C.intervalEnd, Literal(e)))
        for et in f0["event_time"]:
            G.add((op, T2C.eventTime, Literal(et)))
        for f in fs:
            st = f["stats"]
            if st:
                note = BNode()
                G.add((op, T2C.factSource, note))
                G.add((note, RDFS.label, Literal(f"{f['subj']}-{rel}->{f['obj']}")))
                G.add((note, T2C.subjParticipation, Literal(st["subj_participation"])))
                G.add((note, T2C.objParticipation, Literal(st.get("obj_participation"))))
                G.add((note, T2C.objsPerSubjFracOne, Literal(st["objs_per_subj"]["frac_one"])))
                G.add((note, T2C.subjsPerObjFracOne, Literal(st["subjs_per_obj"]["frac_one"])))
    return G


def add_domain_or_range(G, prop, pred, classes):
    if len(classes) == 1:
        G.add((prop, pred, classes[0]))
    elif classes:
        u = BNode()
        G.add((u, RDF.type, OWL.Class))
        lst = BNode()
        Collection(G, lst, classes)
        G.add((u, OWL.unionOf, lst))
        G.add((prop, pred, u))


def build_shacl(g, schema, facts):
    O = Namespace(f"http://text2cypher.local/onto/{g}#")
    S = Namespace(f"http://text2cypher.local/shapes/{g}#")
    G = Graph()
    for p, n in [("", S), ("o", O), ("sh", SH), ("xsd", XSD), ("rdf", RDF)]:
        G.bind(p, n)
    out_by_subj, in_by_obj = defaultdict(list), defaultdict(list)
    for f in facts:
        out_by_subj[f["subj"]].append(f)
        in_by_obj[f["obj"]].append(f)
    for e in schema["entities"]:
        cls = e["label"]
        ns = iri(S, cls + "Shape")
        G.add((ns, RDF.type, SH.NodeShape))
        G.add((ns, SH.targetClass, iri(O, cls)))
        G.add((ns, SH.closed, Literal(True)))                       # C2
        ign = BNode()
        Collection(G, ign, [RDF.type] + [iri(O, m) for m in META_PROPS])
        G.add((ns, SH.ignoredProperties, ign))
        for p, t in list(e["properties"].items()) + [("name", "str")]:
            ps = BNode()
            G.add((ns, SH.property, ps))
            G.add((ps, SH.path, iri(O, p)))
            G.add((ps, SH.datatype, DTYPE.get(t, XSD.string)))
            if not t.startswith("list"):
                G.add((ps, SH.maxCount, Literal(1)))
        rels = defaultdict(list)
        for f in out_by_subj[cls]:
            rels[f["rel"]].append(f)
        for rel, fs in rels.items():
            ps = BNode()
            G.add((ns, SH.property, ps))
            G.add((ps, SH.path, iri(O, rel)))
            objs = sorted({f["obj"] for f in fs})
            if len(objs) == 1:                                       # C1
                G.add((ps, SH["class"], iri(O, objs[0])))
            else:
                alts = []
                for o in objs:
                    b = BNode()
                    G.add((b, SH["class"], iri(O, o)))
                    alts.append(b)
                lst = BNode()
                Collection(G, lst, alts)
                G.add((ps, SH["or"], lst))
            # C1 ở mức Violation; bản số và tính bắt buộc tách riêng cho từng cặp lớp (qualified shape, mức Warning)
            for f in fs:
                add_qualified(G, ns, iri(O, rel), iri(O, f["obj"]), inverse=False,
                              mandatory=f["mandatory_subj"], one=f["obj_cardinality"] == "one")
        for f in in_by_obj[cls]:                                     # phía đầu cuối của quan hệ
            # Nhiều lớp có thể cùng trỏ vào cls qua R: chỉ đếm láng giềng thuộc lớp f["subj"] (sh:qualifiedValueShape)
            add_qualified(G, ns, iri(O, f["rel"]), iri(O, f["subj"]), inverse=True,
                          mandatory=f["mandatory_obj"], one=f["subj_cardinality"] == "one")
    return G


def add_qualified(G, ns, rel_iri, other_cls, inverse, mandatory, one):
    if not (mandatory or one):
        return
    ps, vs = BNode(), BNode()
    G.add((ns, SH.property, ps))
    if inverse:
        inv = BNode()
        G.add((inv, SH.inversePath, rel_iri))
        G.add((ps, SH.path, inv))
    else:
        G.add((ps, SH.path, rel_iri))
    G.add((vs, SH["class"], other_cls))
    G.add((ps, SH.qualifiedValueShape, vs))
    if mandatory:                                                    # C4
        G.add((ps, SH.qualifiedMinCount, Literal(1)))
    if one:                                                          # bản số
        G.add((ps, SH.qualifiedMaxCount, Literal(1)))
    G.add((ps, SH.severity, SH.Warning))       # ngưỡng 95% trên dữ liệu, không tuyệt đối


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=GRAPHS)
    a = ap.parse_args()
    from pyshacl import validate
    for d in ["owl", "shacl", "alignment"]:
        (CARDS / d).mkdir(parents=True, exist_ok=True)
    summary = {}
    sp = CARDS / "owl_shacl_summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text())
    for g in a.graphs:
        schema, card, card_ent, facts, align = decide(g)
        owl_g, sh_g = build_owl(g, schema, card_ent, facts), build_shacl(g, schema, facts)
        owl_p, sh_p = CARDS / f"owl/{g}.ttl", CARDS / f"shacl/{g}.ttl"
        owl_g.serialize(owl_p, format="turtle")
        sh_g.serialize(sh_p, format="turtle")
        # Kiểm chứng (bài 5.3, verification): đọc lại được, và shapes hợp lệ theo SHACL-SHACL
        Graph().parse(owl_p), Graph().parse(sh_p)
        conforms, _, msg = validate(Graph(), shacl_graph=sh_g, meta_shacl=True)
        (CARDS / f"alignment/{g}.json").write_text(json.dumps(align, indent=1, ensure_ascii=False))
        compared = [x for x in align if x["agree"] is not None]
        dis = defaultdict(int)
        for x in compared:
            if not x["agree"]:
                dis[x["fact"]] += 1
        summary[g] = {
            "data_card": card is not None,
            "classes": len(schema["entities"]), "relation_variants": len(facts),
            "object_properties": len({f["rel"] for f in facts}),
            "owl_triples": len(owl_g), "shacl_triples": len(sh_g), "shapes_valid": conforms,
            "C3_interval_relations": sum(1 for f in facts if len(f["interval"]) == 2),
            "C4_mandatory_subj": sum(1 for f in facts if f["mandatory_subj"]),
            "C4_mandatory_obj": sum(1 for f in facts if f["mandatory_obj"]),
            "graph_info_vs_data_compared": len(compared),
            "graph_info_vs_data_disagree": dict(dis),
        }
        print(g, json.dumps(summary[g], ensure_ascii=False), flush=True)
    sp.write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
