"""Dựng sẵn prompt cho Teacher (Gemma 4 31B) để sinh trên GPU thuê, GIỐNG HỆT giao thức zero-shot của CypherBench.

Ba nhiệm vụ (xem reports/BAO_CAO.md mục 3.2):
  A : test 2.348 câu (7 đồ thị)            -> đo baseline Teacher (greedy)
  B : train art + biology + soccer          -> sinh dữ liệu chưng cất (greedy + lấy mẫu)
  C : dev terrorist_attack                  -> mốc Teacher trên dev (greedy)

Chỉ nhiệm vụ B (dữ liệu train) bỏ câu hỏi trùng (cùng đồ thị, cùng nội dung sau khi chuẩn hóa).
A và C là tập đánh giá nên giữ nguyên toàn bộ (test đủ 2.348 câu để so với các bài báo).
Ghi runpod/teacher_prompts.jsonl: {"task","qid","graph","user"}; "user" là nội dung tin nhắn user,
chat template được áp trên máy GPU bằng tokenizer của Teacher.
Chạy: cd src && ../.venv-cb/bin/python teacher_build_prompts.py
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from cb_common import NL2CYPHER_PROMPT_DEFAULT, load_split
from cb_protocols import load_schema

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "A": ("test", ["company", "fictional_character", "flight_accident", "geography", "movie", "nba", "politics"]),
    "B": ("train", ["art", "biology", "soccer"]),
    "C": ("train", ["terrorist_attack"]),
}


def main():
    out = ROOT / "runpod"
    out.mkdir(parents=True, exist_ok=True)
    schemas = {}
    counts, dropped = Counter(), Counter()
    rows = []
    for task, (split, graphs) in TASKS.items():
        seen = set()
        for x in load_split(split, set(graphs)):
            key = (x.graph, " ".join(x.nl_question.lower().split()))
            if task == "B" and key in seen:
                dropped[task] += 1
                continue
            seen.add(key)
            if x.graph not in schemas:
                schemas[x.graph] = load_schema(x.graph).to_str(exclude_description=True)
            user = NL2CYPHER_PROMPT_DEFAULT.format(schema=schemas[x.graph], question=x.nl_question)
            rows.append({"task": task, "qid": x.qid, "graph": x.graph, "user": user})
            counts[(task, x.graph)] += 1
    path = out / "teacher_prompts.jsonl"
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    meta = {
        "n": len(rows),
        "per_task": {t: sum(v for (tt, _), v in counts.items() if tt == t) for t in TASKS},
        "per_task_graph": {f"{t}/{g}": v for (t, g), v in sorted(counts.items())},
        "dropped_duplicates": dict(dropped),
        "sha256_16": sha,
        "prompt_template": "NL2CYPHER_PROMPT_DEFAULT (cypherbench/baseline/zero_shot_nl2cypher.py)",
    }
    (out / "teacher_prompts_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
