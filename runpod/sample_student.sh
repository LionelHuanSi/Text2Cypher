#!/bin/bash
# Bước (b): S-exec (adapter ở HuggingFace) sinh greedy + 8 mẫu trên dev terrorist_attack. Chạy vài phút.
# Cần đăng nhập HuggingFace trước (hf auth login) vì repo adapter để riêng tư.
set -e
export HF_HOME=/workspace/hf
python - <<'PY'
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
base = "Qwen/Qwen3-4B-Instruct-2507"
ad = snapshot_download("huan07112005/t2c-pilot-adapters", allow_patterns=["exec/*"])
try:
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
except TypeError:
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, ad + "/exec").merge_and_unload()
m.save_pretrained("s_exec_merged", safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained("s_exec_merged")
GenerationConfig.from_pretrained(base).save_pretrained("s_exec_merged")
print("đã gộp adapter exec")
PY
python gen_teacher.py --prompts student_prompts_exec.jsonl --model s_exec_merged --out out_sample/exec \
  --tasks C --sample_tasks C --n_samples 8 --temperature 0.7 --top_p 0.95 2>&1 | tee gen_sample.log
wc -l out_sample/exec/*.jsonl
tar czf sample_out.tgz out_sample gen_sample.log
echo XONG
