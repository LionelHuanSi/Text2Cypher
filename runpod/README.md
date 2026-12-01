# Chạy Teacher (Gemma 4 31B) trên GPU thuê RunPod

Mục tiêu: sinh Cypher cho 3 nhiệm vụ (A test 2.348 câu, C dev 1.442 câu, B train 7.087 câu × 5 lần) trong một lần thuê,
**khoảng 2–3 giờ, khoảng 5–10 USD**. Phần chạy Cypher và chấm điểm làm trên máy cá nhân (Neo4j ở máy).

Thông số đã kiểm trước trên máy cá nhân (27/11/2026) với bộ tách từ thật của Gemma 4:
- mô hình `google/gemma-4-31B-it`: không khóa, giấy phép Apache 2.0, không bắt buộc token HuggingFace;
- prompt sau chat template có đúng 1 token `<bos>`; tắt chế độ suy nghĩ thì template tự chèn kênh suy nghĩ rỗng;
- prompt trung bình 758 token, dài nhất 1.089 token (giới hạn 4.096 là đủ); tổng 8,25 triệu token đầu vào;
- 2.348 prompt test giống hệt từng ký tự với prompt đã dùng cho Qwen 7B ở Giai đoạn 1.

## Chuẩn bị trên máy cá nhân (đã làm)

```bash
cd src && ../.venv-cb/bin/python teacher_build_prompts.py      # tạo runpod/teacher_prompts.jsonl (10.877 dòng, sha256 ea012bb7c1f0dca3)
```
Hai file cần tải lên máy thuê: `runpod/gen_teacher.py` và `runpod/teacher_prompts.jsonl` (khoảng 31 MB).

## Bước 1. Tạo máy (pod) trên RunPod

- GPU: **1 × H100 80GB** (hoặc **A100 80GB**, rẻ hơn, chậm hơn một chút).
- Template: **RunPod PyTorch** (có JupyterLab để tải file lên và tải về).
- Container disk: 50 GB. **Volume disk: 150 GB**, gắn vào `/workspace` (trọng số mô hình khoảng 62 GB).
- Bấm Deploy, đợi máy chạy, mở **JupyterLab**.

## Bước 2. Cài đặt và tải mô hình (khoảng 10–20 phút)

Trong JupyterLab: tải `gen_teacher.py` và `teacher_prompts.jsonl` vào `/workspace`, rồi mở Terminal:

```bash
cd /workspace
mkdir -p /workspace/tmp && export TMPDIR=/workspace/tmp
pip install --no-cache-dir --ignore-installed PyJWT     # PyJWT do Ubuntu cài, pip không gỡ được (lỗi 27/11/2026)
pip install --no-cache-dir -U vllm
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
export HF_HOME=/workspace/hf
python -c "from huggingface_hub import snapshot_download as s; print(s('google/gemma-4-31B-it'))"
```
(Bản huggingface_hub mới đã bỏ lệnh `huggingface-cli`; dùng hàm Python ở trên hoặc lệnh `hf download`.)
Nếu vLLM báo không hỗ trợ `gemma4`, cài bản mới theo hướng dẫn chính thức của vLLM cho Gemma 4:
```bash
pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly/cu129 --extra-index-url https://download.pytorch.org/whl/cu129
```

## Bước 3. Chạy thử 49 câu test (bắt buộc, vài phút)

```bash
export HF_HOME=/workspace/hf
python gen_teacher.py --prompts teacher_prompts.jsonl --out out_smoke --tasks A --smoke 7 2>&1 | tee smoke.log
```
Kiểm ngay trong log:
- dòng `số <bos>: 1` (nếu lớn hơn 1, script tự dừng);
- dòng `stop_token_ids: [1, 106, 50]`;
- tốc độ `câu/s`.

Nén và tải `out_smoke/` về máy (JupyterLab: chuột phải, Download). Trên máy cá nhân:
```bash
.venv-cb/bin/python src/teacher_collect.py --src <thư mục out_smoke đã tải> --slug gemma-4-31b-it-smoke
.venv-cb/bin/python src/cb_evaluate.py --pred_dir results/cypherbench/teacher/gemma-4-31b-it-smoke/test --split test
```
**Chỉ chạy tiếp khi cả ba điều đúng:**
1. định dạng: `empty`, `multi_line`, `truncated`, `thinking_or_template_leak` gần 0%; `not_cypher_start` dưới 2%;
2. EX trên 49 câu khoảng 65–90% (49 câu nên dao động lớn; mốc công bố là 77,6%);
3. tốc độ đủ để chạy hết trong khoảng 2 giờ.

Nếu một điều sai: dừng, sửa, chạy thử lại. Máy vẫn chạy nên chỉ mất vài phút tiền thuê.

## Bước 4. Chạy đủ (khoảng 1–2 giờ)

```bash
export HF_HOME=/workspace/hf
nohup python gen_teacher.py --prompts teacher_prompts.jsonl --out out --tasks A C B > full.log 2>&1 &
tail -f full.log            # Ctrl+C chỉ thoát xem log, không dừng chương trình
```
- Chạy theo thứ tự A (test), C (dev), rồi B (train). Mỗi lô 512 câu được ghi ngay ra file.
- Nếu bị ngắt: chạy lại đúng lệnh trên, script tự bỏ qua câu đã xong.

## Bước 5. Kiểm tra và tải kết quả về

```bash
wc -l out/*.jsonl           # mong đợi: A_greedy 2348, C_greedy 1442, B_greedy 7087, B_sample 7087
tar czf teacher_out.tgz out full.log smoke.log
```
Tải `teacher_out.tgz` về máy cá nhân, giải nén vào `runpod/out/`, rồi chạy `src/teacher_collect.py` để kiểm tra.

## Bước 6. Xóa máy thuê

Trong trang RunPod: **Terminate** pod và **xóa volume**. Chỉ "Stop" thì volume 150 GB vẫn bị tính tiền.

## Sau khi có kết quả (trên máy cá nhân)

```bash
.venv-cb/bin/python src/teacher_collect.py
.venv-cb/bin/python src/cb_evaluate.py --pred_dir results/cypherbench/teacher/gemma-4-31b-it/test --split test
.venv-cb/bin/python src/cb_evaluate.py --pred_dir results/cypherbench/teacher/gemma-4-31b-it/dev --split train --graphs terrorist_attack
```
Điền kết quả vào tài liệu "Phương án Giai đoạn 2" (mục Kết quả Teacher) và `reports/BAO_CAO.md`.

---

# Đo Student zero-shot (Qwen3-4B-Instruct-2507) trên GPU rẻ (29/11/2026)

Mục đích: EX và tỷ lệ vi phạm ontology của Student chưa train, trên toàn bộ train (7.087 câu, nhiệm vụ B) và dev
(1.442 câu, nhiệm vụ C). **Không chạy test** (nhiệm vụ A): test chỉ chạy một lần ở cuối.
Dùng lại `gen_teacher.py` và `teacher_prompts.jsonl`, chỉ đổi `--model`; chỉ greedy (`--n_samples 0`).
Đã kiểm trên máy: chat template của Qwen3-4B-Instruct-2507 không có thẻ suy nghĩ, không có `<bos>`, token kết thúc [151645, 151643].

- GPU: 1 GPU từ 24 GB (RTX 4090, RTX 3090, L4, A5000...), khoảng 0,3–0,7 USD/giờ. Bỏ tích Auto-Deploy; Volume 40 GB.
- Cài đặt như Bước 2 ở trên, tải `Qwen/Qwen3-4B-Instruct-2507` (khoảng 8 GB).
- Chạy thử: `python gen_teacher.py --prompts teacher_prompts.jsonl --model Qwen/Qwen3-4B-Instruct-2507 --out out_student_smoke --tasks C B --n_samples 0 --smoke 5`
- Chạy đủ: `python gen_teacher.py --prompts teacher_prompts.jsonl --model Qwen/Qwen3-4B-Instruct-2507 --out out_student --tasks C B --n_samples 0 > student.log 2>&1`
- Kiểm: `wc -l out_student/*.jsonl` phải là C_greedy 1442, B_greedy 7087. Tải về rồi Terminate.

---

# Chạy thử chưng cất: S-exec và S-onto-plan (30/11/2026)

Mục đích: xem kế hoạch theo ontology có giúp Student hơn SFT thường không, trước khi chạy đủ các nhánh.
Train Qwen3-4B-Instruct-2507 bằng LoRA (rank 64, alpha 128, lr 1e-4, 2 epoch; theo Struct-SQL) trên 5.805 câu train
đã lọc theo đa số và sửa bằng ontology (src/build_sft_data.py), rồi sinh câu trên dev terrorist_attack (1.442 câu).

## Chuẩn bị trên máy cá nhân (đã làm)

```bash
.venv-cb/bin/python src/build_sft_data.py
B=$(mktemp -d) && mkdir -p $B/data_sft/exec $B/data_sft/onto_plan
cp runpod/{train_student.py,gen_teacher.py,pilot.sh,student_prompts_exec.jsonl,student_prompts_onto_plan.jsonl} $B/
cp data/sft/exec/train.jsonl $B/data_sft/exec/ && cp data/sft/onto_plan/train.jsonl $B/data_sft/onto_plan/
tar czf runpod/pilot_bundle.tgz -C $B .
```
Chạy thử script train trên máy (Mac, mô hình 1,5B, 24 câu): loss 1,40 xuống 0,30; lưu adapter và mô hình gộp được.

## Trên RunPod

- GPU: 1 GPU từ 24 GB, nên chọn 48 GB (L40S, A6000) hoặc H100 nếu giá hợp lý. Volume 60 GB. Bỏ tích Auto-Deploy.
- Tải `pilot_bundle.tgz` vào `/workspace`, mở Terminal:
```bash
cd /workspace && tar xzf pilot_bundle.tgz
mkdir -p /workspace/tmp && export TMPDIR=/workspace/tmp
pip install --no-cache-dir --ignore-installed PyJWT
pip install --no-cache-dir -U vllm peft
export HF_HOME=/workspace/hf
python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-4B-Instruct-2507'))"
SMOKE=1 bash pilot.sh 2>&1 | tee smoke.log          # vài phút: kiểm train, gộp, sinh câu
nohup bash pilot.sh > pilot.log 2>&1 &               # chạy đủ
tail -f pilot.log
```
- Nếu báo hết bộ nhớ khi train: thêm `--micro_tokens 4096` vào lệnh train trong `pilot.sh`.
- Kiểm: `wc -l out_pilot/*/C_greedy.jsonl` phải là 1442 mỗi nhánh. Tải `pilot_out.tgz` về, giải nén vào `runpod/`, rồi **Terminate**.

## Chấm trên máy cá nhân

```bash
for arm in exec onto_plan; do
  .venv-cb/bin/python src/student_extract.py --src runpod/out_pilot/$arm --dst runpod/out_pilot/${arm}_x
  .venv-cb/bin/python src/teacher_exec_train.py --graph terrorist_attack --src runpod/out_pilot/${arm}_x \
    --dst results/cypherbench/student/pilot/$arm
  .venv-cb/bin/python src/repair_eval.py --graph terrorist_attack --src results/cypherbench/student/pilot/$arm
done
```

---

# Lần thuê 2: S-exec-v2, S-DPO, S-exec-raw (01/12/2026)

Gói: `runpod/run2_bundle.tgz` (dựng bằng `src/build_sft_data.py`, `src/build_dpo_data.py`). GPU A40, volume 60 GB.
```bash
cd /workspace && tar xzf run2_bundle.tgz
mkdir -p /workspace/tmp && export TMPDIR=/workspace/tmp
pip install --no-cache-dir --ignore-installed PyJWT && pip install --no-cache-dir -U vllm peft
export HF_HOME=/workspace/hf
python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-4B-Instruct-2507'))"
SMOKE=1 bash run2.sh 2>&1 | tail -20      # khoảng 10 phút
nohup bash run2.sh > run2.log 2>&1 &       # khoảng 6 giờ
```
Kiểm: `wc -l out2/*/C_*.jsonl` (mỗi file 1442). Tải `run2_out.tgz` về, rồi Terminate.
