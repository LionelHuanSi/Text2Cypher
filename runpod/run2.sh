#!/bin/bash
# Lần thuê 2 (01/12/2026): 3 nhánh trên cùng bộ kiểm ontology hiện tại, rồi sinh greedy + 8 mẫu trên dev.
#   1. S-exec-v2 : SFT trên dữ liệu Teacher đã sửa bằng ontology          (data_sft/exec)
#   2. S-DPO     : DPO theo ontology từ S-exec-v2                          (data_dpo)
#   3. S-exec-raw: SFT trên cùng câu nhưng KHÔNG sửa bằng ontology         (data_sft/exec_raw)
#   SMOKE=1 bash run2.sh   # chạy thử: 32 câu / 16 cặp, 20 câu dev
#   nohup bash run2.sh > run2.log 2>&1 &
export HF_HOME=/workspace/hf
S=${SMOKE:+--smoke 32}
SD=${SMOKE:+--smoke 16}
SG=${SMOKE:+--smoke 20}
O=${SMOKE:+smoke_}
gen () {  # $1 = thư mục mô hình, $2 = tên nhánh
  python gen_teacher.py --prompts student_prompts_exec.jsonl --model $1 --out ${O}out2/$2 \
    --tasks C --sample_tasks C --n_samples 8 --temperature 0.7 --top_p 0.95 $SG 2>&1 | tee ${O}gen_$2.log | tail -2
}
python train_student.py --data data_sft/exec/train.jsonl --out ${O}ckpt_exec2 --micro_tokens 4096 $S 2>&1 | tee ${O}train_exec2.log | grep -v Warning | tail -3
gen ${O}ckpt_exec2/merged exec2
python train_dpo.py --base ${O}ckpt_exec2/merged --data data_dpo/train.jsonl --out ${O}ckpt_dpo $SD 2>&1 | tee ${O}train_dpo.log | grep -v Warning | tail -3
gen ${O}ckpt_dpo/merged dpo
rm -rf ${O}ckpt_exec2/merged ${O}ckpt_dpo/merged
python train_student.py --data data_sft/exec_raw/train.jsonl --out ${O}ckpt_raw --micro_tokens 4096 $S 2>&1 | tee ${O}train_raw.log | grep -v Warning | tail -3
gen ${O}ckpt_raw/merged raw
rm -rf ${O}ckpt_raw/merged
for d in exec2 dpo raw; do cp ${O}ckpt_$d/train_log.jsonl ${O}ckpt_$d/train_config.json ${O}out2/$d/ 2>/dev/null; done
tar czf ${O}run2_out.tgz ${O}out2 ${O}train_*.log ${O}gen_*.log
wc -l ${O}out2/*/C_*.jsonl
echo XONG
