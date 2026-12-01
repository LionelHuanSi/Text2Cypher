"""Dựng dữ liệu SFT cho các nhánh Student (chặng 1 và chặng 2 của khung chưng cất có ràng buộc ontology).

Chặng 1, dữ liệu (không dùng gold để chọn hay sửa; gold chỉ dùng để BÁO độ chính xác của dữ liệu):
  - mỗi câu hỏi train có 5 ứng viên của Teacher (1 greedy + 4 mẫu, src/teacher_exec_train.py);
  - giữ câu hỏi nếu kết quả đa số (chạy được, không rỗng) được ít nhất --min_agree ứng viên đồng ý
    (self-consistency, Wang và cộng sự, ICLR 2023); chọn ứng viên đầu tiên có kết quả đa số (ưu tiên greedy);
  - sửa câu đã chọn bằng bộ kiểm ontology (verifier.verify: C1-C5), đo được trên greedy: 68,27 -> 73,04 (mục 3.12).
Chặng 2, đầu ra Student theo nhánh:
  exec        : prompt gốc của CypherBench; đích = câu Cypher đã sửa bằng ontology     (S-exec, Kim & Rush 2016)
  exec_raw    : như exec nhưng KHÔNG sửa bằng ontology (tách tác dụng của chặng dữ liệu)
  plain_plan  : prompt + yêu cầu viết kế hoạch; đích = kế hoạch không có ontology + Cypher  (S-plan, kiểu Struct-SQL)
  onto_plan   : prompt + thẻ ontology + yêu cầu kế hoạch; đích = kế hoạch ontology + Cypher  (S-onto-plan, đề xuất)
  placebo_plan: như onto_plan nhưng thẻ và kế hoạch dùng ontology bị xáo                (S-placebo-plan, đối chứng)
Chỉ dùng 3 đồ thị train (art, biology, soccer). Dev terrorist_attack chỉ có prompt để chấm, không có trong dữ liệu train.

Chạy:  .venv-cb/bin/python src/build_sft_data.py [--min_agree 3]
Ghi:   data/sft/<arm>/train.jsonl ({qid, graph, user, assistant}), runpod/student_prompts_<arm>.jsonl (dev, nhiệm vụ C),
       data/sft/stats.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from onto_plan import make_plan, ontology_card  # noqa: E402
from ontology.verifier import Ontology, verify  # noqa: E402
from teacher_train_summary import majority  # noqa: E402

ARMS = ["exec", "exec_raw", "plain_plan", "onto_plan", "placebo_plan"]
OLD_FMT = ("- Output the Cypher query in a single line, without any additional output or explanation. "
           "Do not wrap the query with any formatting like ```.\n")
PLAN_FMT = ("- First write a short plan, then the Cypher query, in exactly this format:\nPlan:\n<plan lines>\n"
            "Cypher: <the Cypher query in a single line>\n"
            "Do not add any other text. Do not wrap the query with any formatting like ```.\n")
ONTO_HINT = ("- Use the ontology facts after the schema: relation direction (domain -> range), time properties, "
             "whether a relation is optional, and cardinality (a path through a 'many' side can repeat an answer).\n")


def make_prompt(user, arm, card):
    """Chuyển prompt gốc của CypherBench sang prompt của nhánh."""
    if arm in ("exec", "exec_raw"):
        return user
    assert OLD_FMT in user and user.endswith("\nCypher: "), "prompt gốc đã đổi"
    u = user.replace(OLD_FMT, PLAN_FMT + (ONTO_HINT if arm != "plain_plan" else ""))
    head, q = u.rsplit("\n\nQuestion: ", 1)
    q = q[: -len("\nCypher: ")]
    if arm != "plain_plan":
        head += "\n\n" + card
    return head + "\n\nQuestion: " + q + "\n"


def make_target(cypher, question, arm, onto, plac):
    if arm in ("exec", "exec_raw"):
        return cypher
    mode = {"plain_plan": "plain", "onto_plan": "onto", "placebo_plan": "placebo"}[arm]
    return make_plan(cypher, question, plac if arm == "placebo_plan" else onto, mode) + "\nCypher: " + cypher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_agree", type=int, default=3)
    a = ap.parse_args()
    prompts = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "runpod/teacher_prompts.jsonl")}
    src = ROOT / "results/cypherbench/teacher/gemma-4-31b-it/train_exec"
    out = {arm: [] for arm in ARMS}
    stats = {}
    for g in ["art", "biology", "soccer"]:
        onto, plac = Ontology(g), Ontology(g, placebo=True)
        cards = {"onto": ontology_card(onto), "placebo": ontology_card(plac)}
        st = Counter()
        for r in map(json.loads, open(src / f"{g}.jsonl")):
            st["n"] += 1
            c = r["candidates"]
            sig, votes = majority(c)
            if not sig or votes < min(a.min_agree, len(c)):
                continue
            chosen = next(x for x in c if x["sig"] == sig)
            q_fixed, applied, _ = verify(chosen["cypher"], r["question"], onto)
            st["kept"] += 1
            st["kept_correct_before_fix"] += chosen["ex"]
            st["fixed"] += q_fixed != chosen["cypher"]
            user = prompts[r["qid"]]["user"]
            for arm in ARMS:
                card = cards["placebo" if arm == "placebo_plan" else "onto"]
                out[arm].append({"qid": r["qid"], "graph": g, "user": make_prompt(user, arm, card),
                                 "assistant": make_target(chosen["cypher"] if arm == "exec_raw" else q_fixed,
                                                          r["question"], arm, onto, plac)})
        stats[g] = {"n": st["n"], "kept": st["kept"], "kept_pct": round(100 * st["kept"] / st["n"], 2),
                    "precision_before_fix": round(100 * st["kept_correct_before_fix"] / st["kept"], 2),
                    "fixed_by_ontology": st["fixed"]}
    # dev: chỉ prompt (nhiệm vụ C), để chấm
    dev_onto, dev_plac = Ontology("terrorist_attack"), Ontology("terrorist_attack", placebo=True)
    dev = [p for p in prompts.values() if p["task"] == "C"]
    for arm in ARMS:
        d = ROOT / "data/sft" / arm
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train.jsonl", "w") as f:
            for x in out[arm]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        card = ontology_card(dev_plac if arm == "placebo_plan" else dev_onto)
        with open(ROOT / f"runpod/student_prompts_{arm}.jsonl", "w") as f:
            for p in dev:
                f.write(json.dumps({**p, "user": make_prompt(p["user"], arm, card)}, ensure_ascii=False) + "\n")
    tot = {k: sum(s[k] for s in stats.values()) for k in ("n", "kept", "fixed_by_ontology")}
    tot["precision_before_fix"] = round(sum(s["precision_before_fix"] * s["kept"] for s in stats.values()) / tot["kept"], 2)
    stats["TOTAL"] = tot
    stats["dev_prompts"] = len(dev)
    (ROOT / "data/sft/stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
