"""Gom kết quả Teacher tải về từ GPU thuê, kiểm tra định dạng, và chuẩn bị thư mục để chấm bằng cb_evaluate.py.

Đọc  : runpod/out/{A,B,C}_greedy.jsonl, runpod/out/B_sample.jsonl
Ghi  : results/cypherbench/teacher/<slug>/{test,dev,train}/predictions.jsonl  (từ bản greedy)
       results/cypherbench/teacher/<slug>/format_report.json
In   : báo cáo định dạng để quyết định "chạy tiếp hay dừng" sau lần chạy thử.

Chạy: .venv-cb/bin/python src/teacher_collect.py [--src runpod/out] [--slug gemma-4-31b-it]
Sau đó chấm (Neo4j của các đồ thị tương ứng phải đang chạy):
  .venv-cb/bin/python src/cb_evaluate.py --pred_dir results/cypherbench/teacher/<slug>/test --split test
  .venv-cb/bin/python src/cb_evaluate.py --pred_dir results/cypherbench/teacher/<slug>/dev --split train --graphs terrorist_attack
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = {"A": "test", "B": "train", "C": "dev"}
EXPECTED = {"A": 2348, "B": 7087, "C": 1442}
CYPHER_START = re.compile(r"^\s*(MATCH|OPTIONAL\s+MATCH|CALL|WITH|UNWIND|RETURN)\b", re.I)


def fmt_stats(preds):
    c = Counter()
    for p, fr, n in preds:
        c["n"] += 1
        if not p:
            c["empty"] += 1
        if "\n" in p:
            c["multi_line"] += 1
        if p and not CYPHER_START.match(p):
            c["not_cypher_start"] += 1
        if fr == "length":
            c["truncated"] += 1
        if re.search(r"<\|?(channel|think|start_of_turn|end_of_turn)", p) or "thought" in p.lower()[:20]:
            c["thinking_or_template_leak"] += 1
        c["gen_tokens_sum"] += n or 0
    n = max(c["n"], 1)
    return {"n": c["n"], **{k: f"{c[k]} ({100 * c[k] / n:.1f}%)" for k in
                            ["empty", "multi_line", "not_cypher_start", "truncated", "thinking_or_template_leak"]},
            "gen_tokens_mean": round(c["gen_tokens_sum"] / n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "runpod/out"))
    ap.add_argument("--slug", default="gemma-4-31b-it")
    args = ap.parse_args()
    src = Path(args.src)
    dst = ROOT / "results/cypherbench/teacher" / args.slug
    report = {}
    for task, split in SPLIT_DIR.items():
        f = src / f"{task}_greedy.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        uniq = {r["qid"]: r for r in rows}
        d = dst / split
        d.mkdir(parents=True, exist_ok=True)
        with (d / "predictions.jsonl").open("w") as w:
            for r in uniq.values():
                w.write(json.dumps({"qid": r["qid"], "graph": r["graph"], "pred_cypher": r["pred_cypher"],
                                    "raw": r["raw"]}, ensure_ascii=False) + "\n")
        report[f"{task}_greedy"] = {"rows": len(rows), "unique_qids": len(uniq), "expected_full_run": EXPECTED[task],
                                    **fmt_stats([(r["pred_cypher"], r["finish_reason"], r["gen_tokens"])
                                                 for r in uniq.values()])}
    f = src / "B_sample.jsonl"
    if f.exists():
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        flat = [(s["pred_cypher"], s["finish_reason"], s["gen_tokens"]) for r in rows for s in r["samples"]]
        report["B_sample"] = {"rows": len(rows), "unique_qids": len({r["qid"] for r in rows}),
                              "samples_per_row": sorted({len(r["samples"]) for r in rows}), **fmt_stats(flat)}
    cfg = src / "run_config.json"
    if cfg.exists():
        report["run_config"] = json.loads(cfg.read_text())
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "format_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("\nTiêu chí chạy tiếp sau lần chạy thử: empty, multi_line, truncated, thinking_or_template_leak gần 0%;"
          " not_cypher_start dưới 2%; sau đó chấm EX trên phần đã chạy phải ở khoảng 70–85%.")


if __name__ == "__main__":
    main()
