#!/bin/bash
# Chạy thử chưng cất trên GPU thuê: train 2 nhánh (S-exec, S-onto-plan) rồi sinh câu trên dev terrorist_attack.
# Chấm điểm làm trên máy cá nhân (Neo4j ở máy). Xem runpod/README.md, mục "Chạy thử chưng cất".
#   bash pilot.sh            # chạy đủ
#   SMOKE=1 bash pilot.sh    # chạy thử nhanh: 32 câu train, 20 câu dev mỗi nhánh
set -e
export HF_HOME=/workspace/hf
ARMS=${ARMS:-"exec onto_plan"}
EPOCHS=${EPOCHS:-2}
for arm in $ARMS; do
  if [ -n "$SMOKE" ]; then
    python train_student.py --data data_sft/$arm/train.jsonl --out ckpt_smoke_$arm --smoke 32 2>&1 | tee train_smoke_$arm.log
    python gen_teacher.py --prompts student_prompts_$arm.jsonl --model ckpt_smoke_$arm/merged --out out_smoke/$arm \
      --tasks C --n_samples 0 --smoke 20 2>&1 | tee gen_smoke_$arm.log
    rm -rf ckpt_smoke_$arm
    continue
  fi
  python train_student.py --data data_sft/$arm/train.jsonl --out ckpt_$arm --epochs $EPOCHS 2>&1 | tee train_$arm.log
  python gen_teacher.py --prompts student_prompts_$arm.jsonl --model ckpt_$arm/merged --out out_pilot/$arm \
    --tasks C --n_samples 0 2>&1 | tee gen_$arm.log
  cp ckpt_$arm/train_log.jsonl ckpt_$arm/train_config.json out_pilot/$arm/
  rm -rf ckpt_$arm/merged     # mô hình gộp khoảng 8 GB; giữ adapter để dựng lại khi cần
done
if [ -z "$SMOKE" ]; then
  tar czf pilot_out.tgz out_pilot ckpt_*/adapter train_*.log gen_*.log
fi
echo XONG
