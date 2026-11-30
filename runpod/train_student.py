"""Train Student (Qwen3-4B-Instruct-2507) bằng LoRA trên dữ liệu SFT của một nhánh (src/build_sft_data.py).

Cấu hình khởi điểm theo Struct-SQL (Thaker & Bresler 2026, cùng Student): LoRA rank 64, alpha 128, lr 1e-4.
Ở đây dùng LoRA bf16 (không lượng tử hóa 4 bit như QLoRA) vì GPU 24 GB trở lên đủ bộ nhớ cho mô hình 4B, chạy nhanh hơn.
Chỉ tính loss trên phần trả lời (đích), không tính trên prompt.
Câu dài được chuẩn hóa giống lúc chạy: token = chat template(user, add_generation_prompt) + token(đích) + <|im_end|>,
nên prompt lúc train khớp từng token với prompt mà vLLM dựng lúc chấm (runpod/gen_teacher.py).
Sau khi train: gộp LoRA vào mô hình gốc (thư mục <out>/merged) để chấm bằng gen_teacher.py --model <out>/merged.

Chạy:
  python train_student.py --data data_sft/onto_plan/train.jsonl --out ckpt_onto_plan [--epochs 2] [--smoke 16]
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def load_model(name, dtype):
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)


def encode(tok, rows, max_len):
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    out, too_long = [], 0
    for r in rows:
        p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=True, add_generation_prompt=True)
        if isinstance(p, dict) or hasattr(p, "keys"):
            p = p["input_ids"]
        t = tok(r["assistant"], add_special_tokens=False)["input_ids"] + [eos]
        ids = list(p) + t
        if len(ids) > max_len:
            too_long += 1
            continue
        out.append((ids, [-100] * len(p) + t))
    return out, too_long


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--tokens_per_step", type=int, default=32768, help="số token (gồm đệm) mỗi bước cập nhật")
    ap.add_argument("--micro_tokens", type=int, default=8192, help="số token tối đa mỗi lô nhỏ (tránh tràn bộ nhớ)")
    ap.add_argument("--max_len", type=int, default=3072)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0, help="chỉ dùng N câu, 1 epoch (chạy thử)")
    ap.add_argument("--no_merge", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data)]
    if a.smoke:
        rows, a.epochs = rows[:a.smoke], 1
    data, too_long = encode(tok, rows, a.max_len)
    n_tgt = sum(sum(1 for x in lab if x != -100) for _, lab in data)
    print(f"thiết bị {dev} | câu {len(data)} (bỏ {too_long} câu dài hơn {a.max_len}) | "
          f"token TB {sum(len(i) for i, _ in data) / len(data):.0f} | token đích TB {n_tgt / len(data):.0f}", flush=True)

    model = load_model(a.model, dtype).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    def batches():
        """Gom câu có độ dài gần nhau thành lô nhỏ <= micro_tokens (gồm đệm); xáo thứ tự các lô."""
        idx = sorted(range(len(data)), key=lambda i: len(data[i][0]) + random.random())
        out_b, cur, mx = [], [], 0
        for i in idx:
            L = len(data[i][0])
            if cur and max(mx, L) * (len(cur) + 1) > a.micro_tokens:
                out_b.append(cur)
                cur, mx = [], 0
            cur.append(i)
            mx = max(mx, L)
        if cur:
            out_b.append(cur)
        random.shuffle(out_b)
        return out_b

    def collate(b):
        L = max(len(data[i][0]) for i in b)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for k, i in enumerate(b):
            x, y = data[i]
            ids[k, :len(x)] = torch.tensor(x)
            lab[k, :len(y)] = torch.tensor(y)
            att[k, :len(x)] = 1
        return ids.to(dev), lab.to(dev), att.to(dev)

    tok_epoch = sum(max(len(data[i][0]) for i in b) * len(b) for b in batches())
    steps = max(1, math.ceil(a.epochs * tok_epoch / a.tokens_per_step))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(a.warmup * steps), steps)
    print(f"token/epoch (gồm đệm) {tok_epoch} | số bước cập nhật {steps}", flush=True)

    model.train()
    step, acc_tok, acc_loss, acc_n, t0 = 0, 0, 0.0, 0, time.time()
    log = open(out / "train_log.jsonl", "w")
    ep = 0
    while step < steps:
        ep += 1
        for b in batches():
            ids, lab, att = collate(b)
            n_t = int((lab[:, 1:] != -100).sum())
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            (loss * n_t).backward()   # tổng loss theo token đích; chia cho tổng số token đích của bước trước khi cập nhật
            acc_tok += ids.numel()
            acc_loss += float(loss) * n_t
            acc_n += n_t
            if acc_tok >= a.tokens_per_step:
                for p_ in model.parameters():
                    if p_.grad is not None:
                        p_.grad.div_(max(acc_n, 1))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {"step": step, "epoch": ep, "loss": round(acc_loss / max(acc_n, 1), 4),
                       "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 10 == 0 or step == 1 or step == steps:
                    print(rec, flush=True)
                acc_tok, acc_loss, acc_n = 0, 0.0, 0
                if step >= steps:
                    break
    model.save_pretrained(out / "adapter")
    json.dump(vars(a) | {"n_train": len(data), "dropped_too_long": too_long, "steps": steps,
                         "seconds": round(time.time() - t0)}, open(out / "train_config.json", "w"), indent=1)
    if not a.no_merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(out / "merged", safe_serialization=True)
        tok.save_pretrained(out / "merged")
        try:
            from transformers import GenerationConfig
            GenerationConfig.from_pretrained(a.model).save_pretrained(out / "merged")
        except Exception as e:  # noqa: BLE001
            print("không chép được generation_config:", repr(e)[:200])
    print(f"XONG sau {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
