"""DPO theo ontology cho Student (chặng train), bắt đầu từ mô hình SFT đã gộp (vd. ckpt_exec/merged).

Cặp: data/dpo/train.jsonl (src/build_dpo_data.py): câu tốt = câu đích SFT; câu xấu = câu tốt vi phạm đúng một ràng
buộc ontology. Loss = DPO (Rafailov và cộng sự, NeurIPS 2023) + alpha * NLL trên câu tốt (RPO, Pang và cộng sự,
NeurIPS 2024; DPOP, Pal và cộng sự 2024) để không quên cú pháp. Policy = mô hình SFT + LoRA mới; reference = mô hình
SFT (tắt LoRA), log-prob của reference tính một lần trước khi train.
Token hóa giống train_student.py: chat template(user, add_generation_prompt) + token(câu) + <|im_end|>.

Chạy:
  python train_dpo.py --base ckpt_exec/merged --data data_dpo/train.jsonl --out ckpt_dpo [--smoke 16]
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(name, dtype):
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)


def seq_logps(model, batch, dev):
    """Tổng log-prob của phần trả lời cho từng chuỗi trong lô [(ids, n_prompt), ...]."""
    L = max(len(x) for x, _ in batch)
    ids = torch.zeros((len(batch), L), dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.float)
    for k, (x, n_p) in enumerate(batch):
        ids[k, :len(x)] = torch.tensor(x)
        att[k, :len(x)] = 1
        mask[k, n_p:len(x)] = 1
    ids, att, mask = ids.to(dev), att.to(dev), mask.to(dev)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    m = mask[:, 1:]
    return (lp * m).sum(-1), m.sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="mô hình SFT đã gộp")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0, help="trọng số NLL trên câu tốt")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--pairs_per_step", type=int, default=32)
    ap.add_argument("--micro_pairs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--no_merge", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    rows = [json.loads(l) for l in open(a.data)]
    if a.smoke:
        rows = rows[:a.smoke]
    data = []
    for r in rows:
        p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=True, add_generation_prompt=True)
        if isinstance(p, dict) or hasattr(p, "keys"):
            p = p["input_ids"]
        p = list(p)
        c = p + tok(r["chosen"], add_special_tokens=False)["input_ids"] + [eos]
        j = p + tok(r["rejected"], add_special_tokens=False)["input_ids"] + [eos]
        data.append({"c": (c, len(p)), "j": (j, len(p)), "constraint": r.get("constraint", "")})
    print(f"thiết bị {dev} | cặp {len(data)} | token TB {sum(len(d['c'][0]) for d in data) / len(data):.0f}", flush=True)

    model = load_model(a.base, dtype).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"]))
    # log-prob của reference (mô hình SFT, tắt LoRA), tính một lần
    t0 = time.time()
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for i in range(0, len(data), a.micro_pairs):
            b = data[i:i + a.micro_pairs]
            lp, _ = seq_logps(model, [d["c"] for d in b] + [d["j"] for d in b], dev)
            for k, d in enumerate(b):
                d["ref_c"], d["ref_j"] = float(lp[k]), float(lp[len(b) + k])
    print(f"reference xong sau {time.time() - t0:.0f}s", flush=True)

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * ((len(data) + a.pairs_per_step - 1) // a.pairs_per_step)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * steps))) *
                                              max(0.0, 1 - s / steps))
    log = open(out / "train_log.jsonl", "w")
    step = 0
    for _ in range(a.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for s0 in range(0, len(order), a.pairs_per_step):
            idx = order[s0:s0 + a.pairs_per_step]
            agg = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "nll": 0.0}
            for m0 in range(0, len(idx), a.micro_pairs):
                b = [data[i] for i in idx[m0:m0 + a.micro_pairs]]
                lp, n = seq_logps(model, [d["c"] for d in b] + [d["j"] for d in b], dev)
                pc, pj = lp[:len(b)], lp[len(b):]
                rc = torch.tensor([d["ref_c"] for d in b], device=dev)
                rj = torch.tensor([d["ref_j"] for d in b], device=dev)
                z = a.beta * ((pc - rc) - (pj - rj))
                nll = -(pc / n[:len(b)])
                loss = (-F.logsigmoid(z) + a.alpha * nll).sum() / len(idx)
                loss.backward()
                agg["loss"] += float(loss.detach())
                agg["acc"] += float((z > 0).float().sum())
                agg["margin"] += float(z.sum())
                agg["nll"] += float(nll.sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "loss": round(agg["loss"], 4), "reward_acc": round(agg["acc"] / len(idx), 3),
                   "margin": round(agg["margin"] / len(idx), 3), "nll": round(agg["nll"] / len(idx), 4),
                   "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or step == 1 or step == steps:
                print(rec, flush=True)
    model.save_pretrained(out / "adapter")
    json.dump(vars(a) | {"n_pairs": len(data), "steps": steps, "seconds": round(time.time() - t0)},
              open(out / "train_config.json", "w"), indent=1)
    if not a.no_merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(out / "merged", safe_serialization=True)
        tok.save_pretrained(out / "merged")
        try:
            from transformers import GenerationConfig
            GenerationConfig.from_pretrained(a.base).save_pretrained(out / "merged")
        except Exception as e:  # noqa: BLE001
            print("không chép được generation_config:", repr(e)[:200])
    print(f"XONG sau {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
