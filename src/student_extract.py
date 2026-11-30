"""Lấy câu Cypher từ đầu ra của Student (các nhánh có kế hoạch viết "Plan: ... Cypher: <câu>").

Đọc <src>/C_greedy.jsonl (của runpod/gen_teacher.py), ghi <dst>/C_greedy.jsonl với pred_cypher là câu Cypher đã tách,
để chấm tiếp bằng src/teacher_exec_train.py --graph terrorist_attack --src <dst>.
Nhánh exec (không kế hoạch) giữ nguyên. Đếm số câu không có dòng "Cypher:" (lỗi định dạng).

Chạy:  .venv-cb/bin/python src/student_extract.py --src runpod/out_pilot/onto_plan --dst runpod/out_pilot/onto_plan_x
"""
import argparse
import json
import re
from pathlib import Path


def extract(raw):
    m = list(re.finditer(r"(?m)^\s*Cypher:\s*", raw))
    if not m:
        return None
    return raw[m[-1].end():].split("\n```")[0].replace("```cypher", "").replace("```", "").strip().split("\n")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    with open(dst / "C_greedy.jsonl", "w") as f:
        for r in map(json.loads, open(Path(a.src) / "C_greedy.jsonl")):
            n += 1
            if "Plan:" in r["raw"]:
                c = extract(r["raw"])
                if c is None:
                    bad += 1
                    c = ""
                r = {**r, "plan": r["raw"].split("Cypher:")[0].strip(), "pred_cypher": c}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"n": n, "no_cypher_line": bad}))


if __name__ == "__main__":
    main()
