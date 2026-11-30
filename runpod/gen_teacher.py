"""Sinh Cypher bằng Teacher (mặc định Gemma 4 31B) trên GPU thuê, theo giao thức zero-shot của CypherBench.

Thiết kế để không mất tiền oan:
  - ghi kết quả ra file sau MỖI lô (--chunk), máy bị ngắt thì phần đã chạy vẫn còn;
  - chạy lại thì tự bỏ qua câu đã có kết quả (resume);
  - in tốc độ và thời gian còn lại sau mỗi lô;
  - --smoke: chỉ chạy vài câu mỗi đồ thị của nhiệm vụ A để kiểm tra trước khi chạy đủ.

Đầu ra trong --out:
  A_greedy.jsonl, B_greedy.jsonl, C_greedy.jsonl : 1 dòng / câu hỏi (greedy, temperature 0)
  B_sample.jsonl                                  : 1 dòng / câu hỏi, chứa --n_samples mẫu (temperature, top_p)
  run_config.json                                 : thông số, phiên bản, GPU, thời gian

Ví dụ:
  python gen_teacher.py --prompts teacher_prompts.jsonl --out out --tasks A --smoke 7     # chạy thử 49 câu
  python gen_teacher.py --prompts teacher_prompts.jsonl --out out --tasks A C B           # chạy đủ
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

STOP = "\n```"   # giống bản sinh của Giai đoạn 1 (kaggle/dataset/gen_vllm.py)


def clean_prediction(text):
    """Hậu xử lý giống code CypherBench: bỏ fence ``` và khoảng trắng thừa."""
    return text.split(STOP)[0].replace("```cypher", "").replace("```", "").strip()


def load_done(path):
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if line.strip():
            done.add(json.loads(line)["qid"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--out", default="out")
    ap.add_argument("--tasks", nargs="+", default=["A", "C", "B"])
    ap.add_argument("--smoke", type=int, default=0, help="chỉ lấy N câu đầu mỗi đồ thị (chạy thử)")
    ap.add_argument("--n_samples", type=int, default=4, help="số mẫu thêm cho các nhiệm vụ trong --sample_tasks")
    ap.add_argument("--sample_tasks", nargs="+", default=["B"], help="nhiệm vụ được lấy mẫu thêm (mặc định chỉ B)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.92)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enable_thinking", action="store_true", help="mặc định TẮT chế độ suy nghĩ")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.prompts) if l.strip()]
    rows = [r for r in rows if r["task"] in args.tasks]
    if args.smoke:
        per = defaultdict(int)
        keep = []
        for r in rows:
            if per[(r["task"], r["graph"])] < args.smoke:
                keep.append(r)
                per[(r["task"], r["graph"])] += 1
        rows = keep

    # Danh sách việc: (tên file, kiểu, hàng). Greedy cho mọi nhiệm vụ; lấy mẫu thêm cho B.
    jobs = []
    for task in args.tasks:
        task_rows = [r for r in rows if r["task"] == task]
        jobs.append((out / f"{task}_greedy.jsonl", "greedy", task_rows))
        if task in args.sample_tasks and args.n_samples > 0:
            jobs.append((out / f"{task}_sample.jsonl", "sample", task_rows))
    todo_total = 0
    for path, kind, rs in jobs:
        done = load_done(path)
        todo = [r for r in rs if r["qid"] not in done]
        print(f"{path.name}: {len(rs)} câu, đã có {len(rs) - len(todo)}, còn {len(todo)}", flush=True)
        todo_total += len(todo)
    if todo_total == 0:
        print("Không còn gì để chạy.")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import vllm
    import torch

    tok = AutoTokenizer.from_pretrained(args.model)

    def render(r):
        """Áp chat template và TỰ tách từ (tokenize=True) rồi đưa mã token cho vLLM.
        Tránh lỗi hai token <bos> (template đã có <bos>, vLLM tách từ chuỗi lại thêm <bos>)."""
        msgs = [{"role": "user", "content": r["user"]}]
        try:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          enable_thinking=args.enable_thinking)
        except TypeError:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return {"prompt_token_ids": list(ids)}

    first = render(rows[0])["prompt_token_ids"]
    bos = getattr(tok, "bos_token_id", None)
    n_bos = sum(1 for t in first if t == bos)
    print("=== Kiểm tra prompt sau chat template ===")
    print(f"số token: {len(first)} | số <bos>: {n_bos} (phải bằng 1) | token đầu là <bos>: {first[:1] == [bos]}")
    try:
        print(tok.decode(first[-60:]), flush=True)
    except Exception:  # noqa: BLE001
        pass
    if n_bos > 1:
        raise SystemExit("DỪNG: prompt có nhiều hơn 1 token <bos>, kiểm tra lại chat template.")

    tp = max(1, torch.cuda.device_count())
    kw = dict(model=args.model, dtype=args.dtype, tensor_parallel_size=tp, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, seed=args.seed)
    try:  # mô hình đa phương thức: tắt ảnh/âm thanh để tiết kiệm bộ nhớ
        llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "audio": 0})
    except Exception as e:  # noqa: BLE001
        print("limit_mm_per_prompt không dùng được, tải lại không có tùy chọn này:", repr(e)[:300], flush=True)
        llm = LLM(**kw)

    # Token kết thúc lấy từ generation_config của mô hình (Gemma 4 có 3 token: 1, 106, 50)
    eos_ids = []
    try:
        from transformers import GenerationConfig
        e = GenerationConfig.from_pretrained(args.model).eos_token_id
        eos_ids = [e] if isinstance(e, int) else list(e or [])
    except Exception as e:  # noqa: BLE001
        print("Không đọc được generation_config, dùng token kết thúc mặc định của vLLM:", repr(e)[:200], flush=True)
    print("stop_token_ids:", eos_ids, flush=True)
    common = dict(max_tokens=args.max_tokens, stop=[STOP], stop_token_ids=eos_ids or None)
    sp_greedy = SamplingParams(temperature=0.0, **common)
    sp_sample = SamplingParams(n=max(1, args.n_samples), temperature=args.temperature, top_p=args.top_p,
                               seed=args.seed, **common)

    t_start = time.time()
    done_count = 0
    for path, kind, rs in jobs:
        done = load_done(path)
        todo = [r for r in rs if r["qid"] not in done]
        sp = sp_greedy if kind == "greedy" else sp_sample
        for i in range(0, len(todo), args.chunk):
            batch = todo[i:i + args.chunk]
            t0 = time.time()
            outs = llm.generate([render(r) for r in batch], sp)
            with path.open("a") as f:
                for r, o in zip(batch, outs):
                    rec = {"task": r["task"], "qid": r["qid"], "graph": r["graph"], "kind": kind,
                           "prompt_tokens": len(o.prompt_token_ids)}
                    if kind == "greedy":
                        c = o.outputs[0]
                        rec.update(raw=c.text, pred_cypher=clean_prediction(c.text),
                                   finish_reason=c.finish_reason, gen_tokens=len(c.token_ids))
                    else:
                        rec["samples"] = [{"raw": c.text, "pred_cypher": clean_prediction(c.text),
                                           "finish_reason": c.finish_reason, "gen_tokens": len(c.token_ids)}
                                          for c in o.outputs]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_count += len(batch)
            dt = time.time() - t0
            elapsed = time.time() - t_start
            rate = done_count / elapsed
            eta = (todo_total - done_count) / rate if rate else 0
            print(f"[{path.name}] +{len(batch)} trong {dt:.0f}s | tổng {done_count}/{todo_total} | "
                  f"{rate:.2f} câu/s | còn khoảng {eta / 60:.1f} phút", flush=True)

    cfg = {
        "model": args.model, "tasks": args.tasks, "smoke": args.smoke, "dtype": args.dtype,
        "max_model_len": args.max_model_len, "max_tokens": args.max_tokens, "stop": STOP,
        "greedy": {"temperature": 0.0}, "stop_token_ids": eos_ids,
        "sample": {"n": args.n_samples, "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed},
        "enable_thinking": args.enable_thinking, "chat_template": "tokenizer.apply_chat_template, 1 tin nhắn user",
        "vllm_version": vllm.__version__, "torch_version": torch.__version__,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "seconds": round(time.time() - t_start), "generated_this_run": done_count,
        "prompts_file": os.path.basename(args.prompts), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "run_config.json").write_text(json.dumps(cfg, indent=1))
    with (out / "runs.jsonl").open("a") as f:   # nhật ký mọi lần chạy, không ghi đè
        f.write(json.dumps(cfg, ensure_ascii=False) + "\n")
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
