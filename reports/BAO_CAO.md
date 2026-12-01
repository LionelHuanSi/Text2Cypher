# Báo cáo tiến độ: Ontology-Constrained Knowledge Distillation cho Text-to-Cypher

*Cập nhật lần cuối: 20/11/2026. File này được cập nhật sau mỗi bước; mọi số liệu đều có đường dẫn tới kết quả gốc.*

## 0. Mục tiêu, câu hỏi nghiên cứu, tiến độ

**Luận điểm cần chứng minh:** một ontology **xây tự động** cho một KG bất kỳ giúp **mọi model** sinh Cypher đúng hơn, và phần lợi này **vượt hơn những gì schema đã cho**. Sau đó, ontology được dùng để chưng cất xuống Student 1,5B chạy trên thiết bị biên.

| Câu hỏi nghiên cứu | Cách chứng minh | Trạng thái |
|---|---|---|
| **RQ0.** Baseline và điểm yếu là gì? | Tái lập trên CypherBench, phân loại lỗi | Xong (mục 1) |
| **RQ1 (dùng chủ động).** Ontology dùng để kiểm/sửa có vượt schema không? | Cùng dự đoán Teacher, sửa theo schema / schema + ontology / placebo | **Có, trên test:** +3,83 điểm so với schema, +3,28 so với placebo, 90 thắng / 0 thua (mục 2.9) |
| **RQ1.** Ontology tự xây có giúp **vượt hơn schema** không? | So 4 nhánh cùng model, cùng ngân sách: schema-only / schema + `graph_info` (chú thích tay của tác giả) / **ontology tự xây** / placebo | **Chưa chứng minh được với thẻ v0.1.** Đủ 4 nhánh trên 2 backend: C (ontology) = D (placebo) trên cả hai (chênh 0,04 và 0,00 điểm). Mức tăng +3,9 trên MLX đến từ khuôn thẻ (liệt kê lại các mẫu quan hệ đúng hướng), không phải từ tri thức ontology (mục 2.4) |
| **RQ2.** Có giúp **model nào cũng lợi** không? | Lặp RQ1 trên ≥ 3 họ model (Qwen, Llama, Gemma/Phi), nhiều cỡ (1,5B → 7B) | Chưa bắt đầu |
| **RQ3.** Có **tổng quát cho KG bất kỳ** không? | Builder chỉ được nhìn đồ thị train khi thiết kế, rồi chạy nguyên trạng trên 7 đồ thị test chưa thấy; báo kết quả theo từng đồ thị | Chưa bắt đầu |
| **RQ4.** Có **chưng cất** xuống 1,5B mà giữ được lợi ích không? | Teacher + ontology sinh dữ liệu → lọc/DPO theo ontology → Student 1,5B; so EX và tỷ lệ vi phạm với Teacher | Chưa bắt đầu (mục 3) |

**Kết quả chính đến nay:**
- **Ontology dùng chủ động (kiểm/sửa) vượt schema trên test:** EX 21,59 (Teacher) → 28,71 (sửa theo schema) → **32,54** (schema + ontology). Ontology hơn schema +3,83 [3,1; 4,6] và hơn placebo +3,28, với 90 câu thắng / 0 câu thua. Câu hỏi thời gian: 1,7% → 85,0% (mục 2.9).
- **Thêm bước Teacher sửa lại (test):** O+R đạt **34,03**, hơn S+R (29,94) +4,09 và hơn placebo +2,94. Bước sửa lại chỉ thêm +1,49 (dev +5,29), vì luật O_SEMANTIC_DIR chưa từng kích hoạt trên dev đã làm hỏng 42 câu. Các luật đã thử trên dev vẫn không gây câu thua nào (mục 2.11).
- Teacher (Qwen2.5-Coder-7B-Instruct, zero-shot) đạt **21,59% EX** trên test CypherBench.
- **28,5% số câu** sai vì vi phạm schema: đảo hướng, sai kiểu đầu cạnh, hoặc dùng phần tử không tồn tại. Nhóm này **schema đã đủ** để bắt, nên tính cho nhánh schema-only.
- Các nhóm cần **tri thức ngoài schema** có EX gần 0:
  - quan hệ phụ thuộc thời gian: 1,7%;
  - hai quan hệ cùng nối một cặp thực thể, mẫu `(n)=(m)`: 8,5%;
  - UNION: 2,9%;
  - OPTIONAL MATCH: 4,5%.

  Đây là chỗ ontology phải chứng minh giá trị riêng.
- **Thẻ ontology đưa vào prompt (v0.1) chưa cho lợi ích riêng.** Trên MLX, C đạt 25,51 so với A 21,59, nhưng placebo D (cùng khuôn, nội dung bị xáo) cũng đạt 25,47. Trên Kaggle (fp16), C = D = 18,31, cả hai thấp hơn A (20,87). Kết luận: phần lợi trên MLX là do khuôn thẻ (liệt kê lại `(:A)-[:R]->(:B)` đúng hướng), là thông tin schema; các tri thức ontology (nghĩa, bản số, bắt buộc, thời gian) đọc qua prompt **không** giúp model 7B. Hướng tiếp theo: dùng ontology **chủ động** (bộ kiểm/sửa, ràng buộc khi sinh, tín hiệu huấn luyện) thay vì chỉ đưa vào prompt (mục 2.4).

*Đối chiếu với đề cương của thầy:*
- Giai đoạn 1 (chọn baseline, tái hiện, phân tích điểm yếu) tương ứng mục 1.
- Giai đoạn 2:
  - distillation và ràng buộc ontology qua loss/DPO: mục 3;
  - so sánh Student với Teacher theo EX và tỷ lệ vi phạm ontology: mục 3.
- Mục 2 (chứng minh ontology) là phần nền, phải có trước để ràng buộc ở Giai đoạn 2 có cơ sở.

---

## 1. Baseline, tái lập và điểm yếu (RQ0)

### 1.1 Lựa chọn baseline

| | Lựa chọn | Lý do |
|---|---|---|
| **Benchmark** | **CypherBench**: Feng, Papicchio, Rahman, *ACL 2025*, [arXiv:2412.18702](https://arxiv.org/abs/2412.18702) | Dữ liệu đầy đủ, công khai (Apache-2.0); 11 đồ thị Neo4j thật từ Wikidata; **test trên đồ thị chưa từng thấy**, nên đúng bài toán "ontology cho KG bất kỳ"; có metric thực thi chính thức |
| **Phương pháp SOTA cần vượt** | **Cypher-RI**: Su et al., *NeurIPS 2025* | SOTA trên CypherBench: **69,59% EX**, vượt GPT-4o (60,18); **cùng base model 7B** với đề tài |
| **Teacher** | Qwen2.5-Coder-7B (Instruct và base) | Là base model của Cypher-RI, nên so sánh cùng điều kiện; chạy được trên máy cá nhân |
| **Đã loại** | MedT2C (dữ liệu y tế cũ) | Chỉ 2 KG; nhãn gold nhiễu; ontology gần như trùng schema, nên khó chứng minh đóng góp. Giữ y tế làm **ứng dụng demo** của đồ án (cần thầy đồng ý) |

**Mốc công bố cần vượt (EX trên test CypherBench):**

| Model | EX (%) | Nguồn |
|---|---:|---|
| Claude-3.5-Sonnet zero-shot | 61,58 | CypherBench |
| GPT-4o zero-shot | 60,18 | CypherBench |
| Llama3.1-8B zero-shot | 18,82 | CypherBench |
| Llama3.2-3B zero-shot | 11,20 | CypherBench |
| Qwen2.5-Coder-7B zero-shot | 13,12 | Cypher-RI |
| Qwen2.5-Coder-7B SFT (train 85,66, test 44,34) | 44,34 | Cypher-RI |
| **Qwen2.5-Coder-7B Cypher-RI** (RL, 4×A800) | **69,59** | Cypher-RI |

**Khoảng trống nghiên cứu:**
- Chưa có công trình nào trên CypherBench làm distillation xuống model ≤ 3B.
- Chưa có công trình nào dùng ontology tự xây để ràng buộc truy vấn.
- Cypher-RI chỉ học *chọn schema*, không có ràng buộc ontology, và không có model nhỏ.

### 1.2 Dữ liệu

| | Số lượng | Ghi chú |
|---|---|---|
| Train | 8.534 câu, 4 đồ thị (art, biology, soccer, terrorist_attack) | Bài báo ghi 8.817; bản HF hiện tại ít hơn |
| Test | 2.348 câu, 7 đồ thị **khác** (company 347, fictional_character 385, flight_accident 189, geography 366, movie 401, nba 270, politics 390) | Bài báo ghi 2.488 |
| Đồ thị test (bản đầy đủ) | Tổng khoảng 1,8 GB JSON; lớn nhất là politics: 885k thực thể, 1,55 triệu cạnh | Nạp vào 7 Neo4j; kiểm tra bằng cách chạy gold: **2.348/2.348 ra đúng đáp án** |

- **Nguồn:** HF `megagonlabs/cypherbench` revision `fd80c26`, code tác giả commit `4cc727d`. Checksum lưu tại `data/cypherbench/manifest.json`.
- **Mỗi câu gồm:** câu hỏi, Cypher gold, đáp án, loại mẫu MATCH (12 loại) và loại RETURN (6 nhóm).
- **Mỗi thực thể** có QID Wikidata. Nhờ vậy có thể lấy thêm tri thức ontology (phân cấp lớp, mô tả quan hệ, ràng buộc) từ Wikidata, ngoài schema.
- **`graph_info.json`** (tác giả chú thích tay: đối xứng, phụ thuộc thời gian, bản số) được coi là **tri thức có sẵn** của benchmark, **không tính là đóng góp** của đề tài.

### 1.3 Metric (dùng nguyên code chính thức, không sửa)

- **EX (Execution Accuracy):** kết quả thực thi khớp đáp án, cho phép hoán vị hàng/cột. Đây là metric chính.
- **PSJS:** độ trùng (Jaccard) giữa subgraph mà phần MATCH lấy ra và subgraph của gold.
- **Exec.:** tỷ lệ truy vấn chạy được.
- **Bổ sung, do đề tài đặt ra:**
  - **tỷ lệ vi phạm ontology/schema** (mục 1.6);
  - khoảng tin cậy 95% bằng bootstrap.

### 1.4 Thiết lập tái hiện

| | Giá trị |
|---|---|
| Model | `Qwen/Qwen2.5-Coder-7B-Instruct` và `Qwen/Qwen2.5-Coder-7B` (base), trọng số bf16 gốc |
| Phần cứng | Apple M5, 32 GB RAM; suy luận bằng MLX |
| Giải mã | Greedy (temperature 0); tối đa 512 token (CypherBench) hoặc 2.000 token (Cypher-RI) |
| Prompt zero-shot | Nguyên văn từ code CypherBench (`src/cb_common.py`): yêu cầu dịch câu hỏi sang Cypher theo schema + 4 quy tắc + schema JSON + câu hỏi |
| Hạ tầng | 7 Neo4j bằng image chính thức `megagonlabs/neo4j-with-loader:2.4`. Loader trong container bị tràn bộ nhớ với movie/politics, nên được chạy từ host bằng **chính loader.py của tác giả**; chấm lần lượt từng đồ thị |

### 1.5 Kết quả tái hiện

**(a) Teacher zero-shot, giao thức CypherBench, đủ 7 đồ thị (2.348 câu):**

| Đồ thị | n | EX | PSJS | Exec. |
|---|---:|---:|---:|---:|
| company | 347 | 16,71 | 23,58 | 80,12 |
| fictional_character | 385 | 22,60 | 35,96 | 76,88 |
| flight_accident | 189 | 43,92 | 52,47 | 91,01 |
| geography | 366 | 23,50 | 34,50 | 81,97 |
| movie | 401 | 19,95 | 28,74 | 73,32 |
| nba | 270 | 22,96 | 36,40 | 77,78 |
| politics | 390 | 13,08 | 21,50 | 72,31 |
| **Tổng** | **2.348** | **21,59** (CI95 19,9–23,3) | **31,65** | **78,02** |

Nguồn: `results/cypherbench/zero_shot/qwen2.5-coder-7b-instruct/metrics.json`

**(b) Đối chiếu mốc 13,12 của Cypher-RI.** Cypher-RI không công bố code và không nói mốc 13,12 được đo bằng prompt nào. Table 6 của bài cho biết họ dùng **bản base**. Ta thử 3 giao thức trên cùng 210 câu (30 câu mỗi đồ thị):

| Giao thức | EX | PSJS | Exec. |
|---|---:|---:|---:|
| Instruct + prompt CypherBench + chat template | 21,90 | 31,01 | 76,19 |
| Base + prompt CypherBench (văn bản thô) | 22,86 | 34,38 | 92,38 |
| **Base + template Cypher-RI** (tự chọn schema 2 lượt, Table 1) | **16,19** (CI95 ≈ 11–21) | 25,97 | 86,67 |
| *Bài báo Cypher-RI* | *13,12* | *22,65* | *62,95* |

Nguồn: `results/cypherbench/protocol_probe/`

**Kết luận:**
- Chỉ "base + template Cypher-RI" có khoảng tin cậy chứa 13,12, nên nhiều khả năng mốc của họ được đo theo cách này.
- Riêng template tự chọn schema đã làm model chưa huấn luyện **giảm khoảng 6 điểm EX** so với đưa toàn bộ schema.
- Exec. vẫn chênh (87 so với 63), có thể do cách giải mã hoặc tách đáp án mà bài không mô tả.

**Mốc dùng trong luận văn:**
1. **21,59**: zero-shot theo giao thức CypherBench. Đây là mốc chính, khắt khe hơn 13,12.
2. **Base + template Cypher-RI**: dùng khi so cùng điều kiện với 13,12 và 69,59.

### 1.6 Điểm yếu của Teacher (2.348 câu)

**Phân loại lỗi tự động** (`src/cb_error_analysis.py`):
- **Cách làm:** đối chiếu Cypher dự đoán với schema, không cần chạy truy vấn.
- **Độ tin cậy:** trên gold không báo nhầm câu nào (0/2.348). Trong 507 câu Teacher trả lời đúng, chỉ 4 câu bị báo vi phạm, và đều là vi phạm thật nằm trong một nhánh `UNION`.

| Loại | Số câu | % toàn bộ | Ví dụ |
|---|---:|---:|---|
| Đúng | 507 | 21,59 | |
| Không chạy được (cú pháp/runtime) | 516 | 21,98 | `OR` giữa hai pattern; `{name IN [...]}` trong node |
| **Đảo hướng quan hệ** | **448** | **19,08** | `(Person)-[:hasBoardMember]->(Company)`, đúng ra phải là `Company → Person` |
| **Sai kiểu hai đầu cạnh** | **171** | **7,28** | `(Country)-[:operatesIn]->(Industry)` |
| **Label/quan hệ/thuộc tính không tồn tại** | **50** | **2,13** | `c.foundedBy.country_of_citizenship`, `[:place_of_birth]` |
| Hợp lệ schema nhưng sai kết quả | 656 | 27,94 | Sai ngữ nghĩa, lọc, gộp nhóm, liên kết thực thể |

- **Vi phạm schema/ontology (3 dòng in đậm):** 669 câu, tức **28,5%**.
- Nếu tính cả các câu không chạy được mà vẫn có vi phạm, có **815 câu sai có ít nhất một vi phạm (34,7%)**.
- Chi tiết: `results/cypherbench/zero_shot/qwen2.5-coder-7b-instruct/error_analysis.json`.

**EX theo loại mẫu truy vấn (yếu nhất):**

| Mẫu | n | EX (%) |
|---|---:|---:|
| Phụ thuộc thời gian (time-sensitive) | 60 | **1,7** |
| UNION | 310 | **2,9** |
| OPTIONAL MATCH | 268 | **4,5** |
| Hai quan hệ cùng nối một cặp thực thể `(n)=(m)` | 94 | 8,5 |
| Lọc bằng WHERE trên kết quả (RETURN `n_where`) | 73 | 5,5 |
| Sắp xếp ORDER BY | 57 | 10,5 |
| *Truy vấn 1 node (để so sánh)* | 61 | *88,5* |

**Theo đồ thị:** khó nhất là politics (13,1) và company (16,7); dễ nhất là flight_accident (43,9).

**Hệ quả cho Giai đoạn 2:**
1. **Đảo hướng, sai kiểu đầu cạnh và phần tử không tồn tại chiếm 28,5% số câu, và đều phát hiện được tự động.** Bộ kiểm vi phạm này dùng được ngay làm (i) bộ lọc dữ liệu chưng cất, (ii) tín hiệu phạt trong loss/DPO, và (iii) metric "tỷ lệ vi phạm ontology".
2. Các nhóm *time-sensitive*, OPTIONAL MATCH (cần biết quan hệ nào không bắt buộc) và cặp hai quan hệ cần tri thức mà schema không nói rõ. Đây là chỗ **ontology chứng minh giá trị riêng**, vượt hơn schema thuần.
3. Lỗi "đảo hướng" bắt được chỉ bằng schema. Vì vậy thí nghiệm phải có nhánh đối chứng **schema-only**, để tách phần đóng góp riêng của ontology.

### 1.7 Chưa làm / cần thầy quyết định

- **Chưa tái hiện huấn luyện RL của Cypher-RI.** Họ cần 4×A800 huấn luyện toàn bộ tham số, và không công bố code hay checkpoint.

**Cách so sánh với Cypher-RI khi không chạy lại được phương pháp của họ:**

1. **So với số công bố.** Đây là cách làm chuẩn khi đối thủ không công bố code. Điều kiện là ta dùng cùng benchmark, cùng tập test (7 đồ thị), cùng metric EX/PSJS/Exec. và cùng code chấm chính thức. Trong bảng kết quả, số của Cypher-RI được đánh dấu "lấy từ bài báo".
2. **Chứng minh thiết lập của ta khớp thiết lập của họ**, bằng các điểm neo tự chạy lại:

| Điểm neo | Bài Cypher-RI | Ta tự chạy | Trạng thái |
|---|---:|---:|---|
| Base 7B zero-shot theo template của họ | 13,12 | 16,19 (CI95 ≈ 11–21, 210 câu) | Khớp trong sai số |
| GPT-4o, Llama3.1-8B… zero-shot | chép từ CypherBench | (dùng cùng code chấm) | Cùng nguồn |
| SFT 7B trên tập train | 44,34 | sẽ chạy (đây cũng là Teacher) | Kế hoạch |

   Nếu SFT tự chạy cũng ra khoảng 44, thiết lập hai bên được coi là tương đương. Khi đó so sánh với 69,59 là có cơ sở.
3. **Nêu rõ chỗ khác biệt** trong bài viết:
   - bản HF có 2.348 câu test, bài báo dùng 2.488;
   - Exec. zero-shot của ta cao hơn;
   - ta báo cả khoảng tin cậy.
4. **Không tuyên bố đánh bại Cypher-RI trên cùng cỡ model** nếu chưa đạt 69,59. Luận điểm chính của đề tài là **hiệu quả**: Student 1,5B, không cần RL trên nhiều GPU, chạy được trên thiết bị biên, có tỷ lệ vi phạm ontology thấp. Câu hỏi đặt ra là Student đạt được bao nhiêu phần trăm EX của Cypher-RI, với số tham số ít hơn bao nhiêu lần.
5. **(Tuỳ chọn, nếu có GPU)** dựng lại Cypher-RI ở quy mô nhỏ, tức RL kiểu GRPO với LoRA trên cùng dữ liệu, để có một baseline do chính ta chạy. Việc này tốn tài nguyên nên chỉ làm khi thầy/hội đồng yêu cầu.

**Đề xuất:** Teacher của đề tài là Qwen2.5-Coder-7B được **SFT/LoRA trên tập train CypherBench**. Thí nghiệm này đồng thời là điểm neo thứ hai ở bảng trên (đối chiếu với 44,34). Làm ở bước chưng cất (mục 3), **sau** khi đã chứng minh ontology ở mục 2.

- **Template Cypher-RI chỉ mới chạy trên 210 câu.** Chạy đủ 2.348 câu cần khoảng 20 giờ máy; sẽ chạy nếu cần một con số đầy đủ.

---

## 2. Chứng minh ontology (RQ1–RQ3, trọng tâm)

### 2.1 Ontology Builder: tự động, cho KG bất kỳ

Đầu vào chỉ gồm: một Neo4j bất kỳ, cộng với các QID Wikidata gắn trên thực thể nếu KG có. **Không dùng `graph_info.json`, không chú thích tay.**

| Thành phần | Nguồn tự động | Dùng để |
|---|---|---|
| Kiểu, quan hệ, **hướng**, cặp kiểu hai đầu | Introspection Neo4j | Kiểm hướng/kiểu (phần này schema đã có; tính cho nhánh schema-only) |
| **Bản số** (một/nhiều), bắt buộc/tuỳ chọn | Thống kê bậc trên dữ liệu Neo4j + ràng buộc Wikidata (P2302 single-value) | Biết khi nào cần `OPTIONAL MATCH`, `DISTINCT`, gộp nhóm |
| **Quan hệ đối xứng** | Wikidata (thuộc tính đối xứng) + kiểm cạnh hai chiều trên dữ liệu | Viết `(a)-[:R]-(b)` vô hướng |
| **Quan hệ phụ thuộc thời gian** | Thuộc tính `start/end_year` trên cạnh + qualifier P580/P582 của Wikidata | Điều kiện thời gian (EX hiện tại: 1,7%) |
| **Nghĩa của quan hệ/thuộc tính** | Mô tả và bí danh của property Wikidata (PID) | Chọn đúng quan hệ theo câu hỏi |
| **Phân cấp lớp** | Wikidata P31/P279 | Chọn đúng label |
| **Từ vựng giá trị** | Giá trị phổ biến của thuộc tính kiểu chuỗi (vd. `gender`) | Lọc đúng giá trị |

**Đầu ra:**
- (a) một **thẻ ontology** ngắn đưa vào prompt;
- (b) một **bộ luật kiểm** (mở rộng `src/cb_error_analysis.py`) dùng để lọc, xếp hạng và sửa truy vấn.

### 2.1b Kết quả Builder v0.1 (đã xong, 19/11/2026)

**Đã chạy** trên 10 đồ thị: 3 đồ thị train (art, soccer, terrorist_attack) và 7 đồ thị test. Biology (2,4 GB) chưa nạp.
- Mỗi đồ thị mất 1–80 giây, không cần người can thiệp.
- Kết quả: `ontology/<graph>.json`. Cache Wikidata (2.150 thực thể, 1,1 MB) lưu ở `ontology/cache/` để tái lập được.

**Cách lấy ngữ nghĩa từ Wikidata:**
- Lấy 12 cạnh mẫu của mỗi quan hệ.
- Tìm thuộc tính Wikidata (PID) nối hai QID ở hai đầu cạnh, theo chiều thuận hoặc ngược.
- Chọn PID có độ phủ cao nhất cộng với độ khớp tên giữa PID và tên quan hệ trong KG.
- Lấy nhãn, mô tả, bí danh và các ràng buộc của PID đó.
- Dùng Action API chứ không dùng SPARQL, vì SPARQL đang bị giới hạn còn 1 truy vấn/phút.

Ví dụ kết quả:

| Quan hệ trong KG | PID tự tìm | Nghĩa (Wikidata) |
|---|---|---|
| `nba.playsFor` | P54 | member of sports team |
| `nba.partOfDivision` | P361 | part of |
| `politics.hasHeadOfGovernment` | P6 | head of government |
| `fictional_character.hasMother` | P25 | mother |
| `flight_accident.involves` | P1876 | vessel |
| `geography.flowsInto` | P403 | mouth of the watercourse (Wikidata: bắc cầu) |

**Đối chiếu với chú thích tay của tác giả** (`graph_info.json`, `ontology/eval_vs_graph_info.json`). Ngưỡng chỉ được chỉnh trên đồ thị train.

| Trường | Train (13 quan hệ) | **Test (51 quan hệ)** |
|---|---:|---:|
| Đối xứng | 100 | **100** |
| Phụ thuộc thời gian | 100 | **100** |
| Bản số phía chủ thể | 92,3 | **96,1** |
| Bản số phía đối tượng | 84,6 | **84,3** |
| Bắt buộc (chủ thể) | 30,8 | 49,0 |
| Bắt buộc (đối tượng) | 53,8 | 78,4 |
| Tìm được PID Wikidata | 100 | **98,0** |

**Nhận xét:**
- Đối xứng, thời gian và bản số khớp 84–100% mà không cần chú thích tay. Như vậy phần tự động thay thế được công chú thích tay cho các trường này.
- Hai đồ thị có quan hệ đối xứng đều được phát hiện đúng bằng hai nguồn độc lập (dữ liệu hai chiều và Wikidata): `hasSpouse`, `hasDiplomaticRelationWith`.
- **Tính "bắt buộc" lệch nhiều là có lý do.** Tác giả chú thích theo khái niệm, ví dụ "mỗi vụ tấn công đều có mục tiêu". Trên dữ liệu thật thì chỉ 6% vụ có cạnh `targets`, vì Wikidata thiếu dữ liệu. Builder báo theo **dữ liệu thật**. Đây mới là điều quyết định truy vấn có cần `OPTIONAL MATCH` hay không, nên ta **không chỉnh để khớp chú thích tay**.
- Một số lệch về bản số cũng do khác nhau giữa khái niệm và dữ liệu. Ví dụ `movie.directedBy`: trên dữ liệu, ≥ 95% phim chỉ có một đạo diễn.

**Các lỗi đã sửa trong quá trình làm** (để minh bạch):
- Mã lớp "symmetric property" ghi nhầm: Q18647515 là *transitive*, mã đúng là Q18647518.
- Ràng buộc "một giá trị" của Wikidata không được áp cho quan hệ có khoảng hiệu lực.
- Chọn PID có xét tên. Trước đó `hasHeadOfGovernment` bị gán nhầm thành "country of citizenship".

**Thẻ ontology** (`src/ontology/card.py`):
- Ba nhánh `auto`, `graphinfo`, `placebo` dùng chung một khuôn thẻ.
- Độ dài thẻ: 430–840 token (auto, placebo) và 160–410 token (graphinfo).
- Placebo có cùng độ dài với auto, nhưng nội dung bị xáo giữa các quan hệ.

### 2.2 Thí nghiệm chứng minh (suy luận, chưa huấn luyện; rẻ, chạy trên máy cá nhân)

Mọi nhánh dùng cùng model, cùng prompt gốc, cùng số token ngữ cảnh và cùng số ứng viên K:

| Nhánh | Model nhận thêm gì | Trả lời câu hỏi |
|---|---|---|
| A. schema-only | Schema gốc + bộ kiểm hướng/kiểu từ schema | Riêng schema đã giúp được bao nhiêu |
| B. schema + `graph_info` | A + chú thích tay của tác giả | Mức trần "tri thức thủ công" |
| **C. ontology tự xây** | A + thẻ ontology + bộ luật ontology | **Đóng góp chính** |
| D. placebo | A + thẻ có cùng độ dài nhưng nội dung ngẫu nhiên hoặc sai | Loại trừ hiệu ứng "prompt dài hơn" |

**Tiêu chí thành công:**
- **C > A có ý nghĩa thống kê** (bootstrap ghép cặp), trên nhiều họ model.
- **C ≈ B hoặc C > B.**
- **D ≈ A.**
- Phần lợi tập trung ở các nhóm cần tri thức ngoài schema: thời gian, OPTIONAL MATCH, UNION, hai quan hệ cùng nối một cặp.

**Model:**
- Qwen2.5-Coder 1,5B / 7B;
- Llama-3.2-3B / Llama-3.1-8B;
- Gemma-2 hoặc Phi.

Đủ để trả lời RQ2.

**Thực hiện thực tế (lần chạy đầu):**
- Nhánh A = kết quả zero-shot ở mục 1.5: prompt chính thức của CypherBench với schema rút gọn, chưa có bộ kiểm.
- Nhánh C = cùng prompt đó, thêm thẻ ontology tự xây ngay sau schema (`--protocol cb_chat_card --card auto`).
- Cả hai: Qwen2.5-Coder-7B-Instruct (MLX), giải mã tham lam, 1 ứng viên/câu, không bộ kiểm, không chọn lọc. Như vậy khác biệt duy nhất là thẻ ontology.

### 2.3 Kết quả nhánh C so với nhánh A (19/11/2026)

*Lưu ý: kết luận của mục này đã bị thay thế bởi mục 2.4. Nhánh placebo cho mức tăng như nhánh C, nên mức tăng dưới đây không phải do nội dung ontology.*

Qwen2.5-Coder-7B-Instruct, 2.348 câu test, so ghép cặp theo từng câu. CI 95% là bootstrap ghép cặp (10.000 lần lấy mẫu lại câu hỏi); p là McNemar chính xác.

| | A. schema-only | C. + ontology tự xây | Chênh (C − A) | CI 95% | p |
|---|---:|---:|---:|---|---:|
| **EX** | 21,59 | **25,51** | **+3,92** | [2,60; 5,24] | 1,2e-8 |
| PSJS | 31,65 | 36,66 | +5,01 | | |
| Exec. | 78,02 | 81,26 | +3,24 | | |
| Câu có ít nhất một vi phạm schema | 34,88% | 30,41% | −4,47 | [−6,09; −2,81] | |
| Câu sai do vi phạm schema (loại 2–4) | 28,49% | 25,26% | −3,24 | [−4,86; −1,62] | |

Số câu chỉ A đúng: 84; chỉ C đúng: 176.

**Theo đồ thị (EX):**

| Đồ thị | A | C | Chênh | CI 95% |
|---|---:|---:|---:|---|
| company | 16,71 | 19,31 | +2,59 | [−0,29; 5,76] |
| fictional_character | 22,60 | 28,31 | +5,71 | [2,86; 8,58] |
| flight_accident | 43,92 | 45,50 | +1,59 | [−4,23; 7,41] |
| geography | 23,50 | 25,68 | +2,19 | [−1,09; 5,74] |
| movie | 19,95 | 25,19 | +5,24 | [1,75; 8,73] |
| nba | 22,96 | 30,74 | +7,78 | [3,70; 11,85] |
| politics | 13,08 | 15,13 | +2,05 | [−1,03; 4,87] |

Cả 7 đồ thị đều tăng; 3 đồ thị tăng có ý nghĩa. Đây là bằng chứng ban đầu cho RQ3: Builder không được chỉnh trên các đồ thị này.

**Phân loại lỗi (số câu / 2.348):**

| Loại | A | C |
|---|---:|---:|
| Đúng | 507 | 599 |
| Không chạy được | 516 | 440 |
| Đảo hướng quan hệ | 448 | 373 |
| Sai kiểu đầu cạnh | 171 | 156 |
| Phần tử không tồn tại | 50 | 64 |
| Hợp lệ schema nhưng sai | 656 | 716 |

**Theo loại câu hỏi (EX), các nhóm thay đổi rõ:**

| Nhóm | n | A | C | Chênh | CI 95% |
|---|---:|---:|---:|---:|---|
| `(n)-(m0*)` | 356 | 38,20 | 49,44 | +11,24 | [7,30; 15,73] |
| `(n)-(m0*),(n)-(m1*)` | 333 | 16,82 | 28,83 | +12,01 | [7,21; 16,82] |
| three-node-groupby | 260 | 20,38 | 25,38 | +5,00 | [1,15; 8,85] |
| time-sensitive | 60 | 1,67 | 8,33 | +6,67 | [1,67; 13,33] |
| `(n)=(m0)` (hai quan hệ cùng nối một cặp) | 94 | 8,51 | 11,70 | +3,19 | [0,00; 7,45] |
| OPTIONAL MATCH | 268 | 4,48 | 6,34 | +1,87 | [−0,75; 4,48] |
| UNION | 310 | 2,90 | 3,23 | +0,32 | [−1,61; 2,58] |
| `(n*)` (chỉ một thực thể) | 59 | 76,27 | 59,32 | **−16,95** | [−27,12; −8,47] |
| comparison | 147 | 40,82 | 34,01 | **−6,80** | [−11,56; −2,72] |

**Diễn giải:**
1. Thẻ ontology giúp rõ nhất ở câu hỏi đi qua quan hệ (các mẫu `(n)-(m)`): model chọn đúng hướng và đúng quan hệ hơn (đảo hướng giảm từ 448 xuống 373 câu).
2. Nhóm thời gian tăng từ 1,7% lên 8,3% nhưng vẫn thấp. Nhóm OPTIONAL MATCH và UNION gần như không đổi: chỉ đưa thông tin "không phải thực thể nào cũng có quan hệ này" vào prompt là chưa đủ để model tự dùng OPTIONAL MATCH.
3. **Tác dụng phụ: nối thừa.** Với câu hỏi chỉ về thuộc tính của một hoặc hai thực thể, model có thẻ hay chèn thêm quan hệ không cần thiết, khiến kết quả rỗng hoặc sai. Ví dụ: "Ukraine International Airlines đặt ở nước nào?" thì C sinh thêm `-[:operatedBy]->(:FlightAccident)`. Số câu có nhiều quan hệ hơn gold: A 148, C 234; riêng nhóm `(n*)` và comparison: 46 lên 76.
4. **Chưa kết luận được "vượt hơn schema" một cách chặt chẽ.** Mức tăng có thể một phần do prompt dài hơn hoặc do nhắc lại schema dưới dạng khác. Cần nhánh D (placebo, cùng độ dài) và nhánh B (`graph_info`).

**Việc tiếp theo cho RQ1:**
- Chạy nhánh D (placebo) và nhánh B (`graph_info`) với cùng model.
- Thẻ v0.2: chỉ đưa các dòng ontology liên quan đến câu hỏi (chọn theo thực thể/quan hệ được nhắc tới), để giảm nối thừa. Thêm gợi ý tường minh cho OPTIONAL MATCH và quan hệ thời gian.
- Thêm bộ kiểm hướng/kiểu sau khi sinh (sửa đảo hướng tự động), áp cho cả A và C.

Kết quả gốc: `results/cypherbench/rq1/qwen7b_instruct_C_auto/` (metrics.json, error_analysis.json), so sánh ghép cặp `results/cypherbench/rq1/compare_A_vs_C.json`.

### 2.4 Kết quả đủ 4 nhánh, 2 backend (20/11/2026): nội dung thẻ không có tác dụng

Hai môi trường chạy độc lập, cùng 9.392 prompt (dựng sẵn bởi `src/kaggle_build_prompts.py`; thẻ nhánh C giống hệt lần chạy MLX):
- **MLX**: Apple M5, bf16, sinh từng câu (A, C, D).
- **Kaggle**: 2x T4, transformers fp16, sinh theo lô có đệm trái (A, B, C, D). Dự kiến dùng vLLM nhưng vLLM 0.6.6 không cài được trên Python 3.13 của Kaggle nên chạy phương án dự phòng; mất 5,6 giờ GPU.

Hai backend cho dự đoán khác nhau nhiều (chỉ 17,8% dự đoán nhánh A giống hệt nhau; bản fp16 hay bọc ```` ```cypher ```` dù prompt cấm), nên **chỉ so trong cùng backend**.

**EX (2.348 câu):**

| Nhánh | MLX bf16 | Kaggle fp16 |
|---|---:|---:|
| A. schema-only | 21,59 | 20,87 |
| B. + `graph_info` (chú thích tay) | chưa chạy | 19,63 |
| C. + ontology tự xây | 25,51 | 18,31 |
| D. + placebo (cùng khuôn, nội dung xáo) | 25,47 | 18,31 |

**So ghép cặp (EX, CI 95% bootstrap, McNemar):**

| So sánh | MLX | Kaggle |
|---|---|---|
| C − A | +3,92 [2,60; 5,24], p = 1,2e-8 | −2,56 [−3,92; −1,24], p = 2e-4 |
| D − A | +3,88 [2,60; 5,20], p = 5e-9 | −2,56 [−3,88; −1,28], p = 1e-4 |
| **C − D** (tác dụng riêng của nội dung ontology) | **+0,04 [−0,77; 0,89]**, p = 1,0 | **0,00 [−0,81; 0,81]**, p = 1,0 |
| C − B | | −1,32 [−2,43; −0,26] |
| B − A | | −1,24 [−2,51; 0,00] |

Vi phạm schema (câu có ít nhất một vi phạm): C − D = −0,26 điểm (MLX) và −0,43 (Kaggle), đều không có ý nghĩa. Theo từng loại câu hỏi (time-sensitive, OPTIONAL MATCH, UNION, `(n)=(m)`), C − D đều nằm trong khoảng ±4 điểm và CI chứa 0.

**Diễn giải:**
1. **Nội dung ontology đọc qua prompt không có tác dụng đo được.** Đây là so sánh quyết định (C − D) và ra 0 trên cả hai backend. Model 7B không tận dụng được nghĩa Wikidata, bản số, tính bắt buộc hay thông tin thời gian khi chúng chỉ là văn bản trong prompt.
2. **Phần tăng +3,9 trên MLX là hiệu ứng khuôn thẻ.** Placebo chỉ xáo thuộc tính, vẫn giữ đúng các dòng `(:A)-[:R]->(:B)`. Việc liệt kê lại hướng quan hệ dưới dạng mẫu Cypher giúp giảm đảo hướng. Đó là thông tin **schema**, không phải ontology. Placebo này vì vậy kiểm soát được nội dung ontology, chưa kiểm soát độ dài thuần (văn bản ngẫu nhiên).
3. **Hiệu ứng khuôn không ổn định:** +3,9 trên bf16, −2,6 trên fp16. Thay đổi prompt có kết quả phụ thuộc môi trường số học, nên một kết quả prompting đơn lẻ không đủ tin cậy cho bài báo.
4. Chú thích tay của tác giả (B) cũng không giúp (−1,24 so với A trên Kaggle). Vậy vấn đề không riêng ở chất lượng ontology tự xây, mà ở **cách dùng**: đưa tri thức vào prompt.

**Hệ quả cho kế hoạch (cần thầy cho ý kiến):**
- Bỏ hướng "thẻ ontology trong prompt" làm đóng góp chính.
- Dùng ontology **chủ động**, ở chỗ model không cần tự đọc hiểu:
  1. *Bộ kiểm + sửa sau khi sinh*: phát hiện vi phạm (đảo hướng, sai đầu cạnh, sai bản số, thiếu OPTIONAL MATCH ở quan hệ không bắt buộc, thiếu điều kiện thời gian) rồi sửa tất định hoặc cho model sinh lại kèm thông báo lỗi cụ thể.
  2. *Chọn ứng viên*: sinh K câu, xếp hạng theo số vi phạm ontology.
  3. *Tín hiệu huấn luyện* (mục 3): lọc dữ liệu chưng cất và cặp DPO theo vi phạm ontology. Đây chính là hướng "Ontology Constraints qua Loss/DPO" trong đề cương; kết quả này là lập luận cho việc phải đưa ontology vào **huấn luyện** thay vì prompt.
- Phép thử vẫn giữ nguyên: mọi cách dùng phải thắng placebo (ontology xáo) trên ít nhất 2 họ model.

Kết quả gốc: `results/cypherbench/rq1/` (MLX) và `results/cypherbench/rq1_kaggle/` (Kaggle), các file `compare_*.json`.

### 2.5 Tham khảo tài liệu: các pipeline nhiều tầng (20/11/2026)

Tra cứu nhanh (arXiv, ACL Anthology, web), tập trung vào Text-to-Cypher và Text-to-SQL chia nhiều bước. Mức kiểm chứng: (đọc) = đã đọc trang bài báo; (tóm tắt) = chỉ qua tóm tắt/nguồn thứ cấp.

| Công trình | Các tầng | Kết quả báo cáo | Liên quan đến mình |
|---|---|---|---|
| **CypherGuard** (Chen, Wen, Zhang, Ozsoy; arXiv 2610.41755, 10/2026) (đọc) | Sinh nháp có thư viện luật + ví dụ truy xuất -> sửa tất định theo schema (sửa kiểu quan hệ, **lật hướng**, xử lý quan hệ hai chiều qua đo tỷ lệ cạnh đối ứng) -> chỉ khi lỗi/rỗng: lật toàn bộ hướng, **dò giá trị literal trong DB**, LLM sửa theo mã lỗi (tối đa 3 vòng) | **CypherBench test 2.348 câu**: gpt-5.4-mini 63,42 -> 88,50; claude-sonnet-4.6 71,76 -> 94,68. Bỏ vòng thực thi mất 10,8 điểm; bỏ few-shot 6,6; bỏ thư viện luật 4,4; bỏ dò literal 2,3 | Đối thủ trực tiếp, cùng benchmark. **Chỉ thử model API**, không thử model mở nhỏ; không báo theo loại câu hỏi; không dùng OPTIONAL MATCH/tính bắt buộc; thời gian chỉ là một luật (B3); không có đối chứng cùng lượng tính toán |
| **LAST-CQ** (Prokopiou và cs.; arXiv 2609.12746, EMNLP 2026 workshop) (đọc) | 5 agent, không huấn luyện: sinh -> chạy -> phát hiện lỗi -> sinh lại kèm phản hồi | Tầng **sửa lỗi** là nguồn lợi chính; phản hồi chi tiết theo schema **không hơn** chuỗi lỗi thô của DB; sinh song song cùng ngân sách làm **giảm** 10–11% | Phần quan trọng là **phát hiện đúng câu sai**, không phải lời nhắc dài. Ontology nên dùng để **phát hiện** lỗi mà schema không bắt được |
| **Multi-Agent GraphRAG** (Gusarov và cs.; arXiv 2511.08274) (đọc) | Sinh -> chạy -> trích thực thể/nhãn/giá trị -> **kiểm tồn tại trong DB**, đề xuất thay thế (Levenshtein + LLM xếp hạng) -> gộp phản hồi, tối đa 4 vòng | 5 đồ thị CypherBench, 150 câu/đồ thị: Qwen3-Coder 45,7 -> 53,4; GPT-4o 56,1 -> 62,9 (chấm bằng LLM, không ablation) | Schema viết dạng mẫu Cypher + giá trị mẫu giúp sinh tốt hơn, khớp với quan sát "khuôn thẻ" ở mục 2.4 |
| **DIN-SQL** (Pourreza, Rafiei; arXiv 2304.11015) (tóm tắt) | Liên kết schema -> **phân loại độ khó/loại câu** -> sinh theo loại -> tự sửa | Mốc gốc của hướng chia nhỏ | Tầng phân loại loại câu: ứng với các nhóm yếu của mình (thời gian, OPTIONAL, UNION) |
| **MAC-SQL, CHESS, CHASE-SQL** (tóm tắt, nguồn thứ cấp) | Chọn/tỉa schema -> tách câu hỏi -> sinh -> tinh chỉnh; CHASE-SQL sinh nhiều ứng viên + bộ xếp hạng | Độ phủ liên kết schema tương quan mạnh với câu đúng (DIN-SQL 69% khi đúng so với 39% khi sai) | Liên kết schema là tầng then chốt |
| **SERL-SQL, LitE-SQL, MSc-SQL, SQuaD-SQL** (tóm tắt) | Model nhỏ: chỉ mục giá trị + truy xuất giá trị theo câu hỏi + liên kết lai; chưng cất từ teacher | Không kiểm chứng số liệu | Hướng cho Student 1,5B: chưng cất cả pipeline |
| **cypher_validator** (PyPI), **CyVer** (Neo4j) (đọc tóm tắt) | Thư viện kiểm Cypher theo schema: nhãn, kiểu quan hệ, thuộc tính, **hướng**; vòng sửa bằng LLM | Công cụ, không có số liệu | Có thể dùng làm đối chứng cho bộ kiểm schema của mình |

**Kết luận cho thiết kế:**
1. Hướng "pipeline nhiều tầng + sửa lỗi theo schema" **đã có người làm mạnh trên đúng CypherBench** (CypherGuard 88,5 với model API). Đóng góp của mình không thể là "pipeline nhiều tầng" nói chung.
2. Khoảng trống còn lại, khớp với đề tài:
   - **Model mở nhỏ** (7B, rồi Student 1,5B chạy trên máy biên): chưa ai báo cáo pipeline kiểu này trên CypherBench.
   - **Tri thức ontology ngoài schema** dùng để *phát hiện và sửa* lỗi: tính bắt buộc -> OPTIONAL MATCH, khoảng thời gian -> lọc thời gian, đối xứng, bản số -> DISTINCT/gộp nhóm, nghĩa Wikidata -> liên kết quan hệ. CypherGuard chỉ có một phần nhỏ dưới dạng luật rời.
   - **Đối chứng chặt**: cùng pipeline chỉ dùng schema (tái hiện lớp sửa tất định kiểu CypherGuard) so với pipeline dùng ontology so với ontology placebo; báo theo loại câu hỏi. Các bài trên đều thiếu.
3. Theo LAST-CQ, đầu tư vào **bộ phát hiện lỗi** quan trọng hơn lời nhắc dài; theo mục 2.4, ontology trong prompt không tác dụng. Vậy ontology nên nằm ở tầng **kiểm tra/sửa** và **chọn ngữ cảnh**, không ở dạng văn bản mô tả.

**Pipeline đề xuất (mỗi tầng có bản schema-only và bản ontology để so):**

| Tầng | Việc | Phần ontology thêm vào (so với schema-only) |
|---|---|---|
| T0 (ngoại tuyến) | Builder ontology; chỉ mục giá trị; thư viện luật mined từ 4 đồ thị train | Bản số, bắt buộc, thời gian, đối xứng, nghĩa Wikidata |
| T1. Liên kết | Trích nhãn/quan hệ/thuộc tính/giá trị trong câu hỏi; dò giá trị trong Neo4j; cắt schema thành lát nhỏ dạng mẫu Cypher | Ghép từ trong câu với quan hệ qua nghĩa và tên Wikidata |
| T2. Phân loại | Loại câu hỏi (cơ bản / so sánh / thời gian / OPTIONAL / UNION / gộp nhóm) | Quan hệ có khoảng thời gian + mốc thời gian -> loại thời gian; quan hệ không bắt buộc -> cân nhắc OPTIONAL |
| T3. Sinh | 1 lần gọi, với lát schema + chỉ dẫn theo loại | |
| T4. Kiểm tĩnh | Hướng, kiểu hai đầu, phần tử lạ, thuộc tính sai nhãn | Thiếu lọc thời gian; đếm không DISTINCT qua quan hệ nhiều-nhiều; quan hệ đối xứng ghi hướng; MATCH bắt buộc trên quan hệ không bắt buộc khi câu hỏi cần giữ cả thực thể không có quan hệ |
| T5. Sửa | Sửa tất định (lật hướng, bỏ hướng) -> chạy -> lỗi/rỗng thì LLM sửa theo mã lỗi, tối đa 3 vòng | Mã lỗi ontology cụ thể |

**Thứ tự thực hiện:** T4 + T5 phần tất định trước, chạy trên dự đoán nhánh A đã có (không cần sinh lại), so 3 bản: schema-only, ontology, ontology placebo. Sau đó T1–T2, rồi vòng sửa có LLM (cần sửa vLLM trên Kaggle).

*Giới hạn của phần tra cứu:* tra nhanh, không phải tổng quan hệ thống; các bài 2026 phần lớn là preprint chưa bình duyệt; số liệu của MAC-SQL/CHESS/CHASE-SQL và nhóm model nhỏ lấy từ nguồn thứ cấp. Phần tra cứu có sự hỗ trợ của công cụ AI.

### 2.6 Thử nghiệm nhỏ: Teacher + ontology ở tầng kiểm/sửa (20/11/2026)

Mục đích: trước khi cài đặt đầy đủ, kiểm tra trên vài câu thật xem ontology có sửa được lỗi mà schema không sửa được không. Đồ thị company, dự đoán zero-shot của Teacher (Qwen2.5-Coder-7B-Instruct).

**Câu hỏi thời gian (3 câu, Teacher sai cả 3).** Lỗi chung: model viết `[:hasCEO {start_year: 1999, end_year: 1999}]` (đòi nhiệm kỳ bắt đầu và kết thúc đúng năm 1999) thay vì lọc khoảng `start <= 1999 AND (end >= 1999 OR end IS NULL)`.

| Cách sửa | Đúng |
|---|---:|
| Chỉ sửa theo ontology (viết lại điều kiện khoảng thời gian, tự động) | 1/3 |
| Chỉ sửa theo schema (lật hướng quan hệ) | 0/3 |
| **Schema (lật hướng) rồi ontology (khoảng thời gian)** | **3/3** |

Hai câu còn sai cả hướng quan hệ; mỗi tầng sửa một lỗi khác nhau, phải ghép mới đúng.

**Câu hỏi OPTIONAL MATCH (3 câu, Teacher sai cả 3).** Lỗi chung: đếm qua quan hệ không bắt buộc trong MATCH bắt buộc nên mất các thực thể có số đếm 0. Bộ phát hiện dùng ontology (quan hệ không bắt buộc, tỷ lệ tham gia thật trong dữ liệu) sinh thông báo lỗi; Teacher sửa lại một lần.

| Thông báo đưa cho Teacher | Đúng |
|---|---:|
| Chung chung ("câu có thể sai, kiểm tra lại") | 0/3 |
| **Từ ontology** ("chỉ 0,2% Company có hasBoardMember ... dùng OPTIONAL MATCH") | **2/3** |

Câu còn sai do đảo **nghĩa** của `subsidiaryOf` giữa hai Company: schema không bắt được (hai đầu cùng kiểu), cần tầng ngữ nghĩa (nghĩa Wikidata) của ontology.

**Nhận xét:**
- Tín hiệu ban đầu tốt nhưng mẫu rất nhỏ (6 câu), chưa kết luận.
- Khác với thẻ ở mục 2.4: ở đây ontology **chỉ ra lỗi cụ thể của câu đang xét** và sửa tự động khi được, thay vì mô tả chung cho model tự đọc.
- Bộ phát hiện bản thử còn báo thừa (đánh dấu cả quan hệ neo có tên riêng); sửa trong bản chính thức.
- Phát hiện thêm loại kiểm tra cần có: hướng **theo nghĩa** cho quan hệ nối cùng kiểu (`subsidiaryOf`, `parentOf`, ...).

**Bước tiếp theo:** cài đặt bộ kiểm/sửa đầy đủ (`src/ontology/verifier.py`), chạy trên toàn bộ 2.348 câu với các nhánh đối chứng: chỉ schema / schema + ontology / schema + ontology placebo / thông báo chung chung.

### 2.7 Pipeline trên tập dev, lần 1 (20/11/2026)

**Thiết lập.** Tập dev = 300 câu lấy ngẫu nhiên từ 3 đồ thị TRAIN (art, soccer, terrorist_attack; 100 câu/đồ thị). Mọi luật chỉ được chỉnh trên tập dev; 7 đồ thị test chỉ chạy một lần khi đã chốt. Teacher = Qwen2.5-Coder-7B-Instruct (MLX), cùng prompt CypherBench. Cùng một dự đoán của Teacher, 8 nhánh:

| Nhánh | Sửa tự động | Teacher sửa lại (1 lần) | EX dev |
|---|---|---|---:|
| A0 | không | không | 27,00 |
| S | schema | không | 31,67 |
| O | schema + ontology | không | 33,67 |
| Op | schema + ontology placebo | không | 32,67 |
| S+R | schema | thông báo schema + lỗi Neo4j | 32,67 |
| O+R | schema + ontology | thông báo schema/ontology + lỗi Neo4j | 34,33 |
| O+G | schema + ontology | thông báo chung chung (cùng tập câu bị đánh dấu) | 34,33 |
| Op+R | ontology placebo | thông báo từ ontology placebo | 33,33 |

**Theo từng luật (thắng / thua so với bước trước):**
- Lật hướng theo schema: kích hoạt 66 câu, +14 / −0.
- Sửa khoảng thời gian theo ontology: kích hoạt 28 câu, +6 / −0.
- Thông báo OPTIONAL từ ontology: kích hoạt 22 câu, +0 / −1.
- Teacher sửa lại nhờ lỗi Neo4j: 55 câu, +2.

**Vấn đề phát hiện được nhờ tập dev (chưa đụng tới test):**
1. Tập dev ngẫu nhiên có quá ít câu ontology nhắm tới (5 câu thời gian, 16 câu OPTIONAL / 300). Bổ sung **dev2** (154 câu chọn có chủ đích từ train: 40 câu thời gian, 60 câu OPTIONAL, 30 câu gom nhóm 3 nút và 24 câu một thực thể để đo báo nhầm).
2. Luật thời gian hiểu `{end_year: null}` là "hiện tại" kể cả khi câu hỏi nói "at any time / either currently or in the past". Theo quy ước rút từ đáp án chuẩn của đồ thị train (173 câu "at any time", 75 câu "either currently or in the past" đều **không** lọc thời gian; 40 câu "currently" lọc `end IS NULL`), luật được sửa để đọc tín hiệu thời gian trong câu hỏi; thêm luật O_TIME_CURRENT.
3. Luật OPTIONAL báo nhầm khi thực thể không phải khóa gom nhóm; sửa: chỉ báo khi thực thể nằm ngoài hàm gộp trong RETURN/WITH.
4. Placebo cũ tình cờ giữ lại dữ kiện thật (khi đồ thị có ít quan hệ, xáo ngẫu nhiên có thể trả `hasHomeVenue` về đúng chỗ). Placebo mới chọn hoán vị không giữ lại dữ kiện then chốt nào (0 quan hệ giữ đúng trên cả 10 đồ thị).

Đang chạy lại 8 nhánh trên dev1 + dev2 (454 câu).

### 2.8 Pipeline trên tập dev, lần 2: dev1 + dev2 = 454 câu (20/11/2026)

Cùng 8 nhánh như mục 2.7, sau khi sửa luật thời gian, luật OPTIONAL và placebo. So ghép cặp (CI 95% bootstrap, McNemar).

**Tổng (454 câu):**

| Nhánh | EX |
|---|---:|
| A0 Teacher | 22,69 |
| S sửa schema | 26,65 |
| **O sửa schema + ontology** | **36,78** |
| Op ontology placebo | 26,65 |
| S+R schema + Teacher sửa lại | 29,07 |
| **O+R ontology + Teacher sửa lại** | **41,19** |
| O+G ontology + thông báo chung chung | 38,11 |
| Op+R placebo + Teacher sửa lại | 29,30 |

| So sánh | Toàn bộ 454 | dev1 ngẫu nhiên (300) | dev2 có chủ đích (154) |
|---|---|---|---|
| S − A0 (schema) | +3,96 [2,2; 5,7] | +4,67 | +2,60 |
| **O − S (ontology vượt schema, sửa tự động)** | **+10,13 [7,3; 13,0]**, +46/−0 | **+4,00 [2,0; 6,3]**, +12/−0 | +22,08 |
| **O − Op (ontology so với placebo)** | **+10,13**, p = 3e-14 | +4,00 | +22,08 |
| **O+R − S+R (khi có Teacher sửa lại)** | **+12,11 [9,0; 15,4]**, +59/−4 | +4,67 | +26,62 |
| O+R − O+G (thông báo ontology so với chung chung) | +3,08 [1,5; 4,9], p = 5e-4 | +1,00 (không ý nghĩa) | +7,14 |
| O+R − Op+R | +11,89 [9,0; 14,8] | +4,67 | +25,97 |

**Theo loại câu hỏi (EX):**

| Nhóm | n | A0 | S | O | Op | S+R | O+R | O+G | Op+R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| time-sensitive | 45 | 0,0 | 0,0 | **84,4** | 0,0 | 0,0 | **84,4** | 84,4 | 0,0 |
| optional-match | 76 | 0,0 | 0,0 | 0,0 | 0,0 | 1,3 | **15,8** | 1,3 | 6,6 |
| `(n)-(m0*)` | 82 | 43,9 | 54,9 | 61,0 | 54,9 | 56,1 | 62,2 | 62,2 | 56,1 |
| three-node-groupby | 46 | 10,9 | 26,1 | 30,4 | 26,1 | 37,0 | 34,8 | 32,6 | 30,4 |
| union | 37 | 8,1 | 8,1 | 8,1 | 8,1 | 10,8 | 10,8 | 8,1 | 10,8 |

**Nguồn gốc phần lợi:**
- 46/46 câu ontology sửa đúng (O so với S) đều nhờ luật **khoảng thời gian** (O_TIME_EQ): kích hoạt 84 lần, **không làm hỏng câu nào**. Teacher gần như luôn viết điều kiện thời gian thành so bằng trên map của quan hệ (`{start_year: Y, end_year: Y}` hoặc `{end_year: null}`); ontology biết quan hệ nào có khoảng thời gian và ngữ nghĩa "end rỗng = còn hiệu lực" nên viết lại đúng. Ở dev1 ngẫu nhiên, phần lợi đến từ các câu "at any time / either currently or in the past": bỏ điều kiện null sai.
- Câu OPTIONAL: thông báo từ ontology đưa EX từ 0 lên 15,8, so với 1,3 (thông báo chung chung) và 6,6 (placebo). Vẫn thấp, còn nhiều dư địa.
- 4 câu thua (O+R so với S+R) đều do luật OPTIONAL báo chồng lên câu đang sai schema. Đã sửa: chỉ báo khi ràng buộc còn lại của thực thể là quan hệ hợp lệ theo schema.

**Lưu ý khi viết bài:** dev2 được chọn có chủ đích vào nhóm ontology nhắm tới, nên con số tổng 454 câu phóng đại so với phân bố tự nhiên; con số đại diện là dev1 (+4,0 điểm) và kết quả trên test.

**Chốt phiên bản:** phần sửa tự động chốt ở commit `648ec50` (verifier v1). Kết quả trên test ở mục 2.9.

### 2.9 Kết quả trên test: sửa tự động, verifier v1 chốt (20/11/2026)

Chạy **một lần** trên 7 đồ thị test (2.348 câu), không chỉnh gì sau khi xem kết quả. Đầu vào là dự đoán zero-shot của Teacher (MLX). So ghép cặp: CI 95% bootstrap, McNemar.

| Nhánh | EX | PSJS |
|---|---:|---:|
| A Teacher zero-shot | 21,59 | 31,65 |
| S sửa theo schema | 28,71 | 42,41 |
| Op sửa theo ontology placebo | 29,26 | 43,09 |
| **O sửa theo schema + ontology** | **32,54** | **46,89** |

| So sánh | Chênh EX | CI 95% | Thắng / thua | McNemar p |
|---|---:|---|---|---|
| S − A (schema) | +7,11 | [6,1; 8,2] | 167 / 0 | 1e-50 |
| **O − S (ontology vượt schema)** | **+3,83** | **[3,1; 4,6]** | **90 / 0** | **2e-27** |
| **O − Op (ontology so với placebo)** | **+3,28** | **[2,6; 4,0]** | **77 / 0** | **1e-23** |
| O − A (tổng) | +10,95 | [9,7; 12,2] | 257 / 0 | 9e-78 |

**Theo đồ thị (O − S):** company +10,7; politics +8,2; nba +7,8. Bốn đồ thị còn lại (fictional_character, flight_accident, geography, movie) +0,0. Ontology chỉ có tác dụng ở các đồ thị có quan hệ mang khoảng thời gian, và không làm hỏng câu nào ở những đồ thị không có.

**Theo loại câu hỏi:**

| Nhóm | n | A | S | Op | O |
|---|---:|---:|---:|---:|---:|
| time-sensitive | 60 | 1,7 | 1,7 | 18,3 | **85,0** |
| three-node-groupby | 260 | 20,4 | 28,9 | 28,9 | 31,5 |
| `(n)-(m0*)` | 356 | 38,2 | 55,9 | 56,7 | 62,1 |
| optional-match | 268 | 4,5 | 4,9 | 4,9 | 5,6 |
| union | 310 | 2,9 | 3,9 | 3,9 | 3,9 |

Các nhóm thường (`(n)-(m0*)`, three-node-groupby) cũng tăng, vì nhiều câu trong đó có điều kiện thời gian ("currently", "in 2010").

**Nhận xét:**
- Kết quả test khớp với dev1 lấy ngẫu nhiên (+4,0), nên dev1 là ước lượng đúng; con số dev2 bị phóng đại như đã lưu ý.
- Không câu nào bị hỏng (0 thua) ở cả ba so sánh: các luật ontology đủ chặt để dùng làm bộ lọc dữ liệu cho Student (mục 3).
- **Placebo rò một phần tri thức thật ở politics.** Hầu hết quan hệ của politics có khoảng thời gian, nên sau khi xáo, hasHeadOfState vẫn nhận được dữ kiện "có khoảng thời gian" (chỉ khác nghĩa và tính bắt buộc). Vì vậy Op nhỉnh hơn S 0,55 điểm và time-sensitive của Op đạt 18,3. Điều này làm phép so O − Op **thận trọng hơn**, không có lợi cho ontology.
- Sửa tự động chưa giúp được OPTIONAL và UNION: các nhóm này cần Teacher viết lại (nhánh +R).

### 2.10 Dev lần 3: Teacher sửa lại, luật OPTIONAL đã chỉnh; chốt (21/11/2026)

| Nhánh (dev 454 câu) | EX |
|---|---:|
| S+R schema + Teacher sửa lại | 29,07 |
| Op+R placebo + Teacher sửa lại | 30,18 |
| O+G ontology + thông báo chung chung | 38,11 |
| **O+R ontology + Teacher sửa lại** | **42,07** (lần 2: 41,19) |

| So sánh | Chênh | Thắng / thua | p |
|---|---:|---|---|
| O+R − S+R | +13,00 [9,9; 16,1] | 59 / **0** | 3e-18 |
| O+R − O+G (thông báo ontology so với chung chung) | +3,96 [2,2; 6,0] | 18 / 0 | 8e-6 |
| O+R − Op+R | +11,89 [9,0; 15,0] | 54 / 0 | 1e-16 |
| O+R − O (phần lợi của bước Teacher sửa lại) | +5,29 [3,3; 7,5] | 24 / 0 | 1e-7 |

- 4 câu thua ở lần 2 đã hết: không còn câu nào bị hỏng ở mọi phép so.
- OPTIONAL: 17,1% (thông báo chung chung 1,3%, placebo 7,9%). Three-node-groupby: 41,3% (chung chung 32,6%).
- **Chốt** phần Teacher sửa lại (tag `repair-v1`). Đang chạy 4 nhánh S+R, O+R, O+G, Op+R trên 7 đồ thị test, một lần, qua đêm.

### 2.11 Kết quả trên test: Teacher sửa lại, `repair-v1` (21/11/2026)

Chạy một lần trên 2.348 câu, 7 đồ thị, MLX bf16, cùng dự đoán Teacher với mục 2.9.

| Nhánh (test 2.348 câu) | EX | CI95 | PSJS | Chạy được |
|---|---:|---|---:|---:|
| A Teacher zero-shot | 21,59 | [19,9; 23,3] | 31,65 | 78,0 |
| S sửa tự động theo schema | 28,71 | [26,9; 30,5] | 42,41 | 78,0 |
| O sửa tự động theo ontology | 32,54 | [30,7; 34,5] | 46,89 | 78,0 |
| S+R schema + Teacher sửa lại | 29,94 | [28,1; 31,8] | 47,59 | 80,4 |
| Op+R placebo + Teacher sửa lại | 31,09 | [29,3; 32,9] | 48,40 | 79,9 |
| O+G ontology + thông báo chung chung | 33,65 | [31,7; 35,6] | 48,71 | 79,1 |
| **O+R ontology + Teacher sửa lại** | **34,03** | [32,2; 35,9] | **51,66** | 79,8 |

| So sánh (ghép cặp) | Chênh | Thắng / thua | p (McNemar) | Trên dev (mục 2.10) |
|---|---:|---|---|---:|
| O+R − S+R | **+4,09** [3,0; 5,3] | 141 / 45 | 1e-12 | +13,00 |
| O+R − Op+R | **+2,94** [2,0; 3,9] | 95 / 26 | 2e-10 | +11,89 |
| O+R − O+G | +0,38 [−0,5; 1,3] | 62 / 53 | 0,46 | +3,96 |
| O+R − O (phần lợi của bước Teacher sửa lại) | +1,49 [0,6; 2,4] | 77 / 42 | 0,002 | +5,29 |
| S+R − S | +1,24 | 29 / 0 | 4e-9 | |
| O+G − O | +1,11 | 29 / 3 | 3e-6 | |

**Kết luận chính:**
- **Ontology vẫn hơn schema và placebo khi có Teacher sửa lại:** O+R hơn S+R +4,09 và hơn placebo +2,94, có ý nghĩa thống kê. Mức chênh với schema gần bằng mức ở phần sửa tự động (+3,83, mục 2.9), tức là bước Teacher sửa lại không làm mất lợi thế của ontology.
- **Bước Teacher sửa lại chỉ thêm +1,49 trên test** (dev +5,29). Thông báo cụ thể theo ontology **không** hơn thông báo chung chung trên test (+0,38, không có ý nghĩa), trái với dev (+3,96).
- **Lần đầu xuất hiện câu thua:** O+R làm hỏng 42 câu mà O đã đúng (trên dev là 0).

**Nguyên nhân của 42 câu thua: luật O_SEMANTIC_DIR chưa được thử trên dev.**

| Luật kích hoạt (O+R so với O) | Số câu | Thắng | Thua |
|---|---:|---:|---:|
| Chỉ O_SEMANTIC_DIR | 391 | 31 | **42** |
| O_OPTIONAL (có hoặc không kèm O_SEMANTIC_DIR) | 78 | 21 | 0 |
| Chỉ luật schema / lỗi thực thi | 617 | 25 | 0 |
| Không có cảnh báo | 1.262 | 0 | 0 |

- **Cả 42 câu thua đều do luật O_SEMANTIC_DIR.** Luật này nhắc Teacher kiểm tra hướng quan hệ theo nghĩa (vd. "x là con của y"). Với quan hệ cùng kiểu đầu (Character–Character: hasFather, hasSpouse, killedBy, hasStudent), Teacher thường đảo hướng sai một truy vấn vốn đúng. Ví dụ "Ai đã giết vợ/chồng của Petyr Baelish?": O viết đúng `(spouse)-[:killedBy]->(killer)`, O+R đảo thành `(spouse)<-[:killedBy]-(killer)`.
- Số câu thua theo đồ thị: fictional_character 16, company 14, politics 6, geography 6.
- **Trên dev, luật này không kích hoạt câu nào** (0/454): các đồ thị train không có quan hệ gây ra nó. Vì vậy luật đã được chốt mà chưa hề được thử. Đây là lỗi quy trình, không phải do tinh chỉnh trên test.
- Thông báo chung chung (O+G) không nêu hướng cụ thể nên gần như không làm hỏng câu nào (3 câu thua, 29 câu thắng). Điều này giải thích vì sao O+G gần bằng O+R trên test.
- **Các luật đã thử trên dev thì giữ được tính chất "không thua"** trên test: OPTIONAL 21/0, luật schema và lỗi thực thi 25/0.

**Theo loại câu hỏi (O+R so với O):**
- OPTIONAL MATCH: 5,6 → **13,1** (21 thắng / 1 thua). So với S+R: 4,9 → 13,1.
- Câu hỏi thời gian: 85,0 → 86,7 (S+R: 3,3).
- Three-node-groupby: 31,5 → 28,1 (3 thắng / 12 thua), phần lớn do O_SEMANTIC_DIR.
- UNION và `(n)=(m)` vẫn rất thấp (4,8 và 20,2). Verifier chưa có luật cho hai loại này.

**Phân tích sau khi xem test, không dùng làm kết quả chính:**
- Nếu bỏ phần sửa lại ở các câu chỉ bị O_SEMANTIC_DIR cảnh báo, O+R sẽ đạt khoảng 34,50 và có 0 câu thua.
- Con số này chỉ để chẩn đoán. Kết quả công bố cho `repair-v1` vẫn là **34,03**.

**Quy tắc mới:**
- Một luật được dùng để sửa trên test chỉ khi đã kích hoạt trên dev đủ số câu, tạm đặt ít nhất 20 câu, và không gây thua trên dev.
- Luật chưa đủ điều kiện vẫn được báo trong vết chạy (trace), nhưng không được gửi cho Teacher.
- Phiên bản tiếp theo (`repair-v2`) cần một tập dev có quan hệ cùng kiểu đầu và cuối, lấy từ đồ thị train, rồi mới chạy test lại một lần.

## 3. Giai đoạn 2: chưng cất có ràng buộc ontology (phương án chốt, 27/11/2026)

Theo góp ý của thầy: **không cải thiện Teacher**. Teacher là một mô hình có sẵn, đạt khoảng 70% trở lên. Đóng góp của đề tài nằm ở **cách đưa ràng buộc ontology vào quá trình chưng cất** xuống mô hình nhỏ.

| Hạng mục | Chốt | Lý do chính |
|---|---|---|
| Dữ liệu | CypherBench (HF `megagonlabs/cypherbench`, rev `fd80c26`): train 8.534 câu / 4 đồ thị, test 2.348 câu / 7 đồ thị chưa thấy | Gold đã được kiểm bằng thực thi; train và test tách theo đồ thị; mọi bài SOTA báo trên đúng 2.348 câu này |
| Teacher | **Gemma 4 31B-it**, zero-shot, prompt và code chấm gốc của CypherBench | Bài CYGNET (2026) đo được 77,6% EX theo đúng giao thức này; mô hình mở, giấy phép Apache 2.0 |
| Student | **Qwen3-4B-Instruct-2507** | Nhỏ hơn Teacher khoảng 7,7 lần; kiến trúc Transformer chuẩn nên train được trên mọi công cụ; Struct-SQL đã dùng làm Student khi chưng cất cho text-to-SQL |
| Chưng cất | Chưng cất mức câu: **SFT** trên đầu ra Teacher, sau đó **DPO** | Teacher và Student khác bộ tách từ nên không chưng cất theo logit được; kế hoạch GR2 ghi "hàm Loss hoặc DPO" |
| Ontology | **4 ràng buộc** kiểm được bằng máy: chiều/kiểu quan hệ, phần tử tồn tại, khoảng thời gian, quan hệ không bắt buộc | Không báo nhầm câu gold nào trên 8.590 câu; đã chứng minh có tác dụng ở mục 2.9 và 2.11 |
| Thước đo | EX (chính), PSJS, Exec, tỷ lệ vi phạm ontology, tỷ lệ giữ lại so với Teacher, độ trễ; so ghép cặp | Giống các bài SOTA để so được; thêm thước đo cho đúng mục tiêu đề tài |

### 3.1 Dữ liệu

**Đã kiểm (27/11/2026):**
- Train 8.534 câu: art 2.972, biology 2.292, soccer 1.828, terrorist_attack 1.442.
- 5 câu hỏi trùng nhau trong cùng đồ thị; 0 câu Cypher gold trùng; 0 đáp án rỗng.
- Test: 2.348/2.348 Cypher gold chạy ra đúng đáp án (mục 1.2).
- Câu hỏi thời gian trong train **chỉ có ở soccer** (80 câu). OPTIONAL MATCH có ở cả 4 đồ thị (60–117 câu mỗi đồ thị).

**Không cần làm sạch nặng như DistilCypherGPT.** Bài đó tự cào dữ liệu từ trang web của trường nên phải chuẩn hóa và kiểm tay. Sau đó họ tăng cường dữ liệu 5 lần rồi chia ngẫu nhiên 80/20, nên câu test thường chỉ là cách diễn đạt khác của câu train; con số 99,5% vì vậy bị thổi phồng. CypherBench đã được tác giả kiểm sẵn: gold chạy được, câu hỏi được kiểm 3 vòng bằng LLM, tập test được đọc lại toàn bộ, truy vấn quá dài hoặc quá chậm đã bị loại, và train/test tách theo đồ thị.

**Các bước chuẩn bị (nhẹ, có lý do):**
1. Nạp đồ thị biology vào Neo4j. Chạy lại toàn bộ 8.534 Cypher gold của train, so với đáp án có sẵn; bỏ câu lệch hoặc quá thời gian (dự kiến gần 0).
2. Bỏ 5 câu hỏi trùng.
3. Chia theo đồ thị: **train chưng cất = art + biology + soccer** (khoảng 7.090 câu); **dev = terrorist_attack** (1.442 câu, đồ thị Student không thấy khi train, giống điều kiện test); test = 7 đồ thị, chỉ chạy một lần. Giữ soccer trong train vì đây là nguồn duy nhất của câu hỏi thời gian.
4. Kiểm bộ kiểm ontology trên Cypher gold: gold đúng thì không được bị báo vi phạm (mục 3.4).
5. Không tăng cường dữ liệu bằng diễn đạt lại, để tránh lỗi rò rỉ như DistilCypherGPT.

**Lưu ý:** CypherBench công khai từ 12/2024, nên Gemma 4 có thể đã thấy tập test khi huấn luyện. Điểm của Teacher trên test chỉ dùng làm mốc tham chiếu. Dữ liệu chưng cất chỉ sinh trên câu hỏi train.

### 3.2 Teacher

**Vì sao không SFT một Teacher riêng.** Không có pipeline nào vừa đạt từ 70% trở lên trên đồ thị chưa thấy, vừa có code, vừa chạy được với tài nguyên của đề tài:

| Ứng viên | EX trên test CypherBench | Lý do không chọn |
|---|---:|---|
| Cypher-RI | 69,59 | Không có code và mô hình; cần 4×A800 |
| CypherSmith | 74,8 | 518 nghìn mẫu, 8×H100; không công bố |
| CYQUARK (4B / 0,8B) | 85,4 / 84,1 | Không có mô hình; nhiều khả năng sinh dữ liệu trên chính đồ thị test |
| SFT Qwen 7B trên train | 44,34 | Dưới 60% (bảng ablation của Cypher-RI) |
| **Gemma 4 31B zero-shot** | **77,6** | **Chọn**: mở, Apache 2.0, tái lập được |
| Gemma 4 26B-A4B (MoE, 3,8B hoạt động) | 64,3 | Dự phòng nếu thiếu tài nguyên |
| Qwen3.6-27B zero-shot | 64,5 (trung bình theo đồ thị) | Dưới 70% |

**Cách chạy (theo bài CYGNET):** CYGNET cho mỗi mô hình sinh Cypher bằng **chính prompt zero-shot của CypherBench** và chấm bằng **code chấm của CypherBench**. Hạ tầng hiện có dùng đúng prompt này (`src/cb_common.py`) và đúng code chấm. Teacher được chạy giải mã greedy trên 2.348 câu test.
- **Tiêu chí chấp nhận:** EX nằm trong khoảng 77,6 ± 3. Nếu thấp hơn 70 thì kiểm tra template chat và độ chính xác số (bf16).
- Chạy thêm trên dev (terrorist_attack) và trên câu train để biết **tỷ lệ Teacher sai trên chính dữ liệu dùng để chưng cất** (so với gold, chỉ để phân tích).

**Cách host:**
- Thuê 1 GPU 80 GB (H100 hoặc A100), chạy **vLLM** ở chế độ bf16 (trọng số khoảng 62 GB), `--max-model-len 4096` (prompt chỉ khoảng 600–1.100 token).
- Bước sinh **không cần Neo4j**: prompt chỉ gồm schema và câu hỏi. Kết quả tải về máy, chạy và chấm trên Neo4j cục bộ.
- Ước tính thô: sinh toàn bộ (test greedy + train 1 greedy và 4 mẫu) mất khoảng 1–2 giờ GPU.

**Kết quả chạy thật (27/11/2026):**

Cấu hình: 1 × H100 80GB trên RunPod; vLLM 0.34.0, torch 2.14.0+cu130; bf16; greedy (temperature 0); max_tokens 512; tắt chế độ suy nghĩ. Lấy mẫu cho train: 4 mẫu, temperature 0,7, top_p 0,95, seed 0. Prompt: `runpod/teacher_prompts.jsonl` (sha256 ea012bb7c1f0dca3). Tổng thời gian sinh 1.152 giây cho 17.964 lượt; tổng chi phí thuê khoảng 4 USD.

| Tập | Số câu | EX | Khoảng tin cậy 95% | PSJS | Chạy được |
|---|---:|---:|---|---:|---:|
| Test (7 đồ thị) | 2.348 | **69,21** | 67,46–71,08 | 86,44 | 98,30 |
| Dev (terrorist_attack) | 1.442 | **87,45** | 85,71–89,11 | 90,33 | 100,00 |

| Đồ thị test | Số câu | EX | PSJS |
|---|---:|---:|---:|
| flight_accident | 189 | 94,71 | 96,98 |
| company | 347 | 72,62 | 86,03 |
| movie | 401 | 70,07 | 83,75 |
| nba | 270 | 69,63 | 84,89 |
| geography | 366 | 68,03 | 82,97 |
| fictional_character | 385 | 67,01 | 86,67 |
| politics | 390 | 55,90 | 88,56 |

Định dạng đầu ra (`results/cypherbench/teacher/gemma-4-31b-it/format_report.json`): 0 câu rỗng, 0 câu lộ template, 0 câu không bắt đầu bằng mệnh đề Cypher; bị cắt 1/7.087 (train greedy) và 1/28.348 (train lấy mẫu).

**Đánh giá:**
- Đạt yêu cầu của thầy (Teacher có sẵn, khoảng 60–70% trở lên), hơn Qwen2.5-Coder-7B zero-shot của Giai đoạn 1 (21,59) là 47,6 điểm.
- **Chưa đạt tiêu chí đã đặt (77,6 ± 3):** thấp hơn mốc CYGNET 8,4 điểm, và khoảng tin cậy không chứa 77,6. Theo kế hoạch, cần kiểm tra trước khi dùng con số này làm mốc chính. Việc cần làm: (1) đối chiếu cấu hình CYGNET (chế độ suy nghĩ, giải mã, giới hạn token, nguồn chạy mô hình); (2) phân tích câu sai, bắt đầu từ politics, nơi PSJS 88,56 nhưng EX chỉ 55,90, tức kết quả gần đúng nhưng chưa khớp. Chưa có kết luận về nguyên nhân.

**Phân tích câu sai của Teacher trên test (27/11/2026):**
- *Cấu hình CYGNET:* code công khai (github.com/softmatsg/thulge-cygnet-rel) không có script sinh cho CypherBench. Phần gọi mô hình cho thấy Gemma được gọi qua API của Google (`google-genai`), nhiệt độ mặc định 0,1, không đặt chế độ suy nghĩ (theo mặc định của API). Bài báo không nêu các thông số này. Vì vậy chưa xác định được nguyên nhân chênh lệch; ghi nhận là khác biệt cách chạy mô hình.
- *Vi phạm schema gần như không còn* (`src/cb_error_analysis.py`): trong 723 câu sai, chỉ 27 câu (1,15% toàn bộ) vi phạm schema (đảo chiều 13, sai kiểu hai đầu 10, phần tử không tồn tại 3); 657 câu (27,98%) hợp lệ theo schema nhưng sai kết quả; 40 câu (1,70%) không chạy được. Với Qwen 7B ở Giai đoạn 1, riêng đảo chiều đã là 19,1%. Hệ quả cho Giai đoạn 2: C1 và C2 gần như không lọc được gì trên dữ liệu của Teacher; giá trị nằm ở C3, C4 và bản số.
- *So kết quả câu sai với gold trên Neo4j* (`src/teacher_diagnose.py`, 683 câu sai nhưng chạy được):

| Loại | Số câu | % câu sai chạy được | % toàn bộ test |
|---|---:|---:|---:|
| Cùng tập dòng, chỉ khác số lần lặp (thiếu hoặc thừa DISTINCT) | 181 | 26,5 | 7,71 |
| Pred trả rỗng, gold không rỗng | 198 | 29,0 | 8,43 |
| Pred là tập con của gold | 38 | 5,6 | 1,62 |
| Pred chứa gold và thừa dòng | 46 | 6,7 | 1,96 |
| Khác số cột | 11 | 1,6 | 0,47 |
| Khác hẳn | 209 | 30,6 | 8,90 |

  EX của CypherBench so đa tập (số dòng phải bằng nhau), nên 181 câu sai chỉ vì trùng dòng. Nhóm trả rỗng (198 câu) thường do tên thực thể hoặc điều kiện lọc khác gold. EX thấp nhất ở OPTIONAL MATCH (45,9), gom nhóm và đếm (52,7) và UNION (63,9).
- *Hệ quả cho chưng cất:* bộ lọc theo đa số kết quả thực thi không phát hiện được lỗi trùng dòng nếu cả 5 ứng viên cùng thiếu DISTINCT. Ràng buộc bản số (quan hệ một-nhiều dẫn tới trùng dòng) là ứng viên bổ sung cho C4, cần kiểm báo nhầm trên gold trước khi thêm.
- Dữ liệu chưng cất (train art, biology, soccer) đã sinh đủ; con số trên không ảnh hưởng tới việc dùng dữ liệu này.

### 3.3 Student

**Qwen3-4B-Instruct-2507**, không dùng chế độ suy nghĩ.
- 4B, nhỏ hơn Teacher (30,7B) khoảng 7,7 lần. Không chọn dưới 3B vì bài *Small Models Struggle to Learn from Strong Reasoners* (ACL Findings 2025) cho thấy Student từ 3B trở xuống không ổn định khi học từ Teacher lớn.
- Kiến trúc Transformer chuẩn: train được bằng TRL/PEFT trên GPU thuê hoặc Kaggle T4, chạy được bằng vLLM và MLX.
- Struct-SQL (2025) đã chưng cất GPT-4o xuống đúng mô hình này cho text-to-SQL (BIRD mini-dev từ 17,0 lên 45,0), nên có tiền lệ.
- **Không chọn Qwen3.5-4B** (dù có sẵn điểm zero-shot 30,39 trên CypherBench): mô hình dùng kiến trúc lai Gated DeltaNet, cần transformers ≥ 5.2 và kernel riêng, rủi ro không chạy được trên T4 và MLX.

### 3.4 Ontology: 4 ràng buộc kiểm được bằng máy

Ontology của mỗi đồ thị gồm schema cộng hai loại dữ kiện lấy từ dữ liệu: quan hệ nào có **khoảng hiệu lực** (start/end), và quan hệ nào **không bắt buộc** (tỷ lệ tham gia dưới 95%). Từ đó sinh 4 ràng buộc và hàm vi phạm V_O(q) = số ràng buộc câu Cypher q phạm.

| Ràng buộc | Mã luật | Lấy từ | Khái niệm chuẩn tương ứng | Ví dụ vi phạm |
|---|---|---|---|---|
| C1. Chiều và kiểu quan hệ | S_DIRECTION, S_ENDPOINT | Schema | `rdfs:domain` / `rdfs:range` | `(Person)-[:hasCEO]->(Company)` |
| C2. Phần tử tồn tại | S_UNKNOWN, S_REL_TYPE | Schema | Shape đóng của SHACL (`sh:closed`) | `[:place_of_birth]` không có trong schema |
| C3. Khoảng thời gian | O_TIME_EQ, O_TIME_OPEN, O_TIME_CURRENT | Thuộc tính start/end trên cạnh | Quan hệ có thời gian hiệu lực (qualifier P580/P582 của Wikidata) | `{start_year: 2010}` thay vì lọc theo khoảng |
| C4. Quan hệ không bắt buộc | O_OPTIONAL | 1 câu đếm trên Neo4j cho mỗi quan hệ | Ràng buộc tham gia (`sh:minCount`, ER participation) | Đếm giải thưởng của mỗi phim bằng MATCH thường |

C1 và C2 là mức schema. C3 và C4 là tri thức ngoài schema: đây là phần riêng của ontology, và placebo xáo chính phần này.

**Cách gọi (thống nhất 29/11/2026):** cả 4 ràng buộc gọi chung là **ràng buộc ontology**. C1 chính là `rdfs:domain`/`rdfs:range` của object property trong OWL (bài 4.3), C2 là shape đóng của SHACL. Chia hai tầng, báo cáo và thí nghiệm cắt bỏ riêng từng tầng:

| Tầng | Ràng buộc | Nguồn |
|---|---|---|
| Cấu trúc | C1 chiều, kiểu; C2 tồn tại | Suy ra được từ schema CypherBench |
| Ngữ nghĩa | C3 thời gian; C4 bắt buộc (bản số nếu thêm) | Học từ dữ liệu và Wikidata, ngoài schema |

Không nhận C1 là điểm mới (Yang và cộng sự 2026 đã dùng câu sai chiều làm câu xấu cho DPO). Điểm mới nằm ở cả bộ ràng buộc, xây theo quy trình ontology, dùng khi chưng cất.

**Cách xây:** tự động, vài giây mỗi đồ thị, **không cần Wikidata**: đọc schema (C1, C2), tìm thuộc tính start/end trên cạnh (C3), đếm tỷ lệ tham gia (C4). Wikidata chỉ dùng cho luật chiều đọc theo nghĩa, mà luật này đã bị bỏ.

**Bằng chứng chọn đúng 4 ràng buộc này:**
1. **Lỗi thật của mô hình:** đảo chiều 19,1%, sai kiểu hai đầu 7,3%, phần tử không tồn tại 2,1% (C1, C2); câu thời gian chỉ đạt 1,7%, OPTIONAL 4,5% (C3, C4) (mục 1.6). Bài CypherBench cũng ghi nhận đảo chiều là lỗi hay gặp, và mô hình nhỏ vi phạm schema nhiều hơn.
2. **Tác dụng đã kiểm chứng (mục 2.9, 2.11):** sửa theo ontology hơn schema +3,83 điểm và hơn placebo +3,28 điểm (90 câu thắng / 0 câu thua); câu thời gian từ 1,7% lên 85,0%; OPTIONAL từ 5,6% lên 13,1%.
3. **Không báo nhầm câu đúng (kiểm ngày 27/11/2026):** 6 luật thuộc C1–C4 báo nhầm **0/10.882 câu gold** (6.242 câu train của art, soccer, terrorist_attack; 2.292 câu train của biology, kiểm ngày 28/11/2026; và 2.348 câu test).
4. **Hai luật bị bỏ vì báo nhầm:**
   - O_SEMANTIC_DIR báo nhầm trên **519/2.348 câu gold test (22%)** và đã làm hỏng 42 câu ở mục 2.11.
   - O_TIME_MISSING báo nhầm **29 câu gold** (24 câu train ở soccer, 5 câu test).
   Điều này khớp với bài *What Does an Ontology Catch?* (2026): bộ kiểm ontology hay báo nhầm và có thể đẩy mô hình "sửa" câu vốn đúng; ontology lấy từ dữ liệu báo nhầm ít hơn ontology viết tay.
5. **Ràng buộc đã có tác dụng khi train:** Yang và cộng sự (IPM 2026) dùng DPO với câu xấu là câu sai chiều quan hệ (tương ứng C1), tăng khoảng 6 điểm EX. C3 và C4 chưa ai dùng trong train.

**Xây ontology theo khóa học thầy giao: "Knowledge Graphs – Foundations and Applications" (openHPI 2023, Harald Sack, FIZ Karlsruhe và KIT; 67 video; slide CC trên Zenodo, đã tải về `references/kg_course_openhpi2023/`).** Quy trình theo bài 5.2, đánh giá theo bài 5.3, căn chỉnh và học ontology theo bài 5.4:

| Bước (bài 5.2: Ontology Development 101, Noy & McGuinness 2001) | Làm cho CypherBench | Bài giảng liên quan | Đầu ra |
|---|---|---|---|
| 1. Miền, mục đích, câu hỏi năng lực | Ontology ứng dụng (application ontology, bài 5.4) cho việc kiểm câu Cypher. Câu hỏi năng lực: R nối loại nào, chiều nào? R có thời hạn hiệu lực không? Thực thể loại A có thể thiếu R không? Lấy theo 12 mẫu MATCH của CypherBench | 5.2, 5.4 | Danh sách câu hỏi năng lực |
| 2. Xem xét tái sử dụng | Schema CypherBench; `graph_info.json`; ràng buộc thuộc tính Wikidata. Nối quan hệ CypherBench với thuộc tính Wikidata là **căn chỉnh ontology** (correspondence 〈e1, e2, r, n〉, n = tỷ lệ cạnh mẫu khớp) | 5.2; 5.4 (alignment); Excursion 4 (Wikidata) | Ontology nền + bảng căn chỉnh |
| 3. Thuật ngữ | Nhãn nút, loại quan hệ, thuộc tính, kèm mô tả Wikidata | 5.2 | Bảng thuật ngữ |
| 4. Lớp và phân cấp | Lớp = nhãn nút; gắn lớp Wikidata qua P31 | 5.2; 4.3 | OWL TBox (Turtle, mở bằng Protégé: Hands-On 4.1) |
| 5. Thuộc tính | Object property = loại quan hệ, có domain/range (C1); datatype property = thuộc tính | 4.3–4.4 | OWL TBox |
| 6. Ràng buộc thuộc tính | C2: shape đóng `sh:closed`. C4: `sh:minCount 1` cho quan hệ bắt buộc. Bản số (`sh:maxCount`, owl:FunctionalProperty), đối xứng, nghịch đảo (bài 4.5). C3: thời gian hiệu lực đặt trên cạnh (reification/RDF*, Excursion 1; qualifier P580/P582 của Wikidata, Excursion 4); luật "đúng tại năm Y" cần luật ngoài OWL (bài 5.1, SWRL/Datalog) | 3.6; 4.4–4.5; 5.1; Excursion 1, 4 | SHACL shapes + luật thời gian |
| 7. Thể hiện | ABox chính là đồ thị Neo4j. Sửa và bổ sung các ràng buộc bằng thống kê trên dữ liệu: **học ontology bằng khai phá dữ liệu liên kết** (statistical schema induction, bài 5.4) | 5.4 | Ràng buộc đã sửa theo dữ liệu |
| Đánh giá (bài 5.3, tiêu chí của Vrandečić 2009) | **Độ chính xác (accuracy):** precision và recall trên gold và trên lỗi thật của mô hình. **Độ đầy đủ (completeness):** trả lời được các câu hỏi năng lực. **Tính nhất quán (consistency):** không mâu thuẫn với dữ liệu thật. **Kiểm chứng và thẩm định** (verification, validation) | 5.3 | Bảng đánh giá |
| Biên dịch (đóng góp của đề tài) | Khóa học dùng SHACL để kiểm **dữ liệu**. Đề tài biên dịch ontology thành 4 ràng buộc để kiểm **câu truy vấn**, và dùng chúng khi train | | Bộ kiểm V_O |

**Vì sao dùng cả OWL và SHACL (bài 3.6, slide "Shapes vs. OWL"):** OWL theo giả định thế giới mở và không có giả định tên duy nhất, nên khó kiểm tra tính đầy đủ và trùng lặp. SHACL kiểm tra theo thế giới đóng. OWL mô tả từ vựng và ngữ nghĩa; SHACL mô tả ràng buộc kiểm tra; luật thời gian nằm ngoài khả năng của OWL (bài 5.1).

**Ontology người khác đã xây (đo ngày 27/11/2026):**

| Nguồn có sẵn | C1, C2 | C3 (thời gian) | C4 (bắt buộc) | Ghi chú |
|---|---|---|---|---|
| Schema CypherBench | Có, chính xác cho đồ thị thuộc tính | Có (thuộc tính start/end) | Không | Là TBox nền |
| `graph_info.json` (tác giả CypherBench chú thích tay, 11 đồ thị) | Không | Có, khớp 100% với dữ liệu | Có, nhưng **lệch dữ liệu ở 65/156 chiều quan hệ (42%)** | Có thêm bản số, đối xứng, quan hệ kéo theo |
| Ràng buộc thuộc tính Wikidata (76 quan hệ đã nối được PID) | domain 74%, range 93% (theo lớp Wikidata) | Gián tiếp (allowed qualifiers 53%) | **Không có loại ràng buộc này** | single-value 14%, nghịch đảo 9%, đối xứng 3% |

**So sánh nguồn cho C4** trên 2.348 câu Qwen 7B đã sinh ở Giai đoạn 1 (đối chiếu với gold):

| Nguồn sự kiện "bắt buộc" | Số câu bị báo | Trong đó sai thật | Độ chính xác | Bắt được câu sai nhóm OPTIONAL |
|---|---:|---:|---:|---:|
| Chú thích tay (`graph_info`) | 34 | 33 | 97,1% | 27/256 |
| Lấy từ dữ liệu | 61 | 57 | 93,4% | 48/256 |

Mọi câu nguồn chú thích tay báo, nguồn dữ liệu cũng báo; nguồn dữ liệu báo thêm 27 câu, 24 câu sai thật. Trên gold, cả hai nguồn đều 0 báo nhầm. **Kết luận:** không xây ontology từ đầu. Lấy schema và `graph_info` làm nền, rồi sửa và bổ sung bằng dữ liệu thật ở chỗ hai bên lệch (chủ yếu là C4). Khớp với bài *What Does an Ontology Catch?* (2026): mỗi nguồn đánh đổi giữa số lỗi bắt được và số báo nhầm, và ontology viết tay có thể mâu thuẫn với chính dữ liệu của nó.

**Nạp biology và kiểm gold (28/11/2026):** tải `biology_simplekg.json` (2,4 GB, sha256 ghi trong `data/cypherbench/manifest.json`), nạp vào Neo4j cổng 15061: 3.719.048 nút, 7.513.599 cạnh. Chạy lại 2.292 câu gold train trên Neo4j và so với `answer_json` của tác giả (`src/cb_verify_gold.py`, so theo đa tập như code chấm EX): **khớp 2.292/2.292**. Kiểm như vậy cho cả 10 đồ thị còn lại (28/11/2026): **khớp 10.882/10.882 câu gold** (train 8.534, test 2.348; `results/cypherbench/gold_check/`), nên cả 11 đồ thị trên máy đúng bản của tác giả. Bộ kiểm V_O (6 luật C1–C4) báo nhầm 0/2.292; luật đã bỏ O_SEMANTIC_DIR báo trên 1.686/2.292 câu gold (74%), thêm một lý do để bỏ.

**Ontology đã xuất ra OWL 2 và SHACL (27–28/11/2026)** bằng `src/ontology/export_owl_shacl.py`:
- Đầu ra cho mỗi đồ thị:
  - `ontology/owl/<g>.ttl`: lớp, thuộc tính dữ liệu, quan hệ có domain/range, quan hệ đối xứng, liên kết Wikidata (`skos:closeMatch`), khoảng thời gian (`t2c:intervalStart`, `t2c:intervalEnd`), và số liệu tham gia lấy từ dữ liệu.
  - `ontology/shacl/<g>.ttl`: shape đóng (C2), `sh:class` trên quan hệ (C1), `sh:minCount 1` cho quan hệ bắt buộc (C4), `sh:maxCount 1` cho bản số một. Ràng buộc lấy từ thống kê (ngưỡng 95%) để mức `sh:Warning`, không phải vi phạm tuyệt đối.
  - `ontology/alignment/<g>.json`: từng dữ kiện, giá trị theo `graph_info`, theo dữ liệu, giá trị chọn và nguồn.
- Quy tắc chọn: C1, C2 theo schema; C3, C4, bản số, đối xứng theo dữ liệu, nếu chưa có dữ liệu thì theo `graph_info`. Cùng các dữ kiện mà bộ kiểm V_O (`src/ontology/verifier.py`) đang dùng, nên ontology và bộ kiểm không lệch nhau.
- Kiểm chứng (bài 5.3, verification): cả 11 đồ thị đọc lại được và shapes hợp lệ theo SHACL-SHACL.

| Đồ thị | Lớp | Quan hệ (biến thể) | C3: quan hệ có khoảng thời gian | C4: bắt buộc phía đầu / phía cuối | Dữ kiện `graph_info` lệch dữ liệu |
|---|---:|---:|---:|---|---:|
| art | 6 | 8 | 0 | 0 / 0 | 11/48 |
| biology | 4 | 5 | 0 | 2 / 1 | 5/30 |
| company | 4 | 6 | 2 | 0 / 1 | 6/36 |
| fictional_character | 4 | 11 | 0 | 2 / 0 | 5/66 |
| flight_accident | 5 | 5 | 0 | 0 / 2 | 7/30 |
| geography | 8 | 12 | 0 | 4 / 2 | 13/72 |
| movie | 7 | 9 | 0 | 1 / 5 | 11/54 |
| nba | 7 | 7 | 2 | 5 / 7 | 1/42 |
| politics | 6 | 11 | 4 | 1 / 1 | 16/66 |
| soccer | 6 | 5 | 2 | 1 / 4 | 7/30 |
| terrorist_attack | 5 | 4 | 0 | 1 / 1 | 6/24 |

Lệch chủ yếu ở tính bắt buộc: 70/166 chiều quan hệ trên 11 đồ thị (65/156 trên 10 đồ thị như đo trước đó, cộng 5/10 của biology). Đối xứng và có thời gian khớp 100%.

**Các sản phẩm còn thiếu của Ontology Development 101 (bổ sung 28/11/2026,** `src/ontology/evaluate_ontology.py`**):**
- Bước 1, câu hỏi năng lực (`ontology/competency_questions.json`): 7 câu, mỗi câu là một truy vấn SPARQL chạy trên OWL hoặc SHACL, gắn với nhóm câu hỏi CypherBench mà nó phục vụ.
- Bước 2, căn chỉnh Wikidata (`ontology/wikidata_alignment.json`): 83 tương ứng 〈quan hệ CypherBench, thuộc tính Wikidata, chiều, n〉, n = tỷ lệ trong 12 cạnh mẫu khớp. 80/83 có n ≥ 0,5. Ba quan hệ không căn chỉnh được: `hasConservationStatus` (biology, không có thuộc tính Wikidata ứng viên), `fromUniverse` của Organization (n = 0,25), `releasedIn` (n = 0,08).
- Bước 3, bảng thuật ngữ (`ontology/terminology.json`): 260 mục (lớp, thuộc tính dữ liệu, quan hệ), kèm số thực thể, số cạnh và nghĩa Wikidata.

**Đánh giá theo bài 5.3 (tiêu chí Vrandečić 2009):**

*Độ đầy đủ* (trả lời được câu hỏi năng lực, tính trên mọi phần tử của schema 11 đồ thị):

| Câu hỏi năng lực | Ràng buộc | Nhóm CypherBench | Trả lời được |
|---|---|---|---|
| CQ1. R nối lớp nào, chiều nào? | C1 | mọi mẫu có cạnh | 69/69 |
| CQ2. Lớp A có thuộc tính, quan hệ hợp lệ nào? | C2 | mọi câu | 62/62 |
| CQ3. R có khoảng hiệu lực không, bằng thuộc tính nào? | C3 | time-sensitive | 15/15 |
| CQ4. A có thể thiếu R không? | C4 | optional-match | 69/69 |
| CQ5. A có một hay nhiều láng giềng qua R? | bản số | three-node-groupby, DISTINCT | 69/69 |
| CQ6. R có đối xứng không? | chiều | cạnh hai đầu cùng lớp | 2/2 |
| CQ7. R tương ứng thuộc tính Wikidata nào? | nghĩa | hiểu câu hỏi | 67/69 |

*Độ chính xác trên gold:* 6 luật C1–C4 báo nhầm **0/10.882** câu gold (toàn bộ train và test).

*Độ chính xác trên lỗi thật của Teacher* (Gemma 4 31B, 2.348 câu test; `ontology/accuracy_teacher.json`):

| Ràng buộc | Số câu bị báo | Trong đó sai thật | Độ chính xác khi báo |
|---|---:|---:|---:|
| C1 (chiều, kiểu) | 24 | 24 | 100,0% |
| C2 (tồn tại) | 5 | 3 | 60,0% |
| C3 (thời gian) | 21 | 12 | 57,1% |
| C4 (bắt buộc) | 57 | 37 | 64,9% |
| Bất kỳ | 104 | 74 | 71,2% |

- Chỉ bắt được 74/723 câu sai (10,2%), vì lỗi của Teacher chủ yếu là lỗi ngữ nghĩa hợp lệ theo schema (mục 3.2). Với Qwen 7B (Giai đoạn 1), độ chính xác khi báo là 99,0% (962/972).
- **Sửa một lỗi của luật O_OPTIONAL (28/11/2026):** khi kiểm trên câu Teacher *đúng*, luật báo 18 lần trong trường hợp thực thể đã chắc chắn có quan hệ đó, do một MATCH bắt buộc khác đã đi qua cùng quan hệ. Khi đó MATCH và OPTIONAL MATCH cho cùng kết quả. Lỗi này không lộ ra trên gold vì gold luôn dùng OPTIONAL MATCH. Sau khi sửa: gold vẫn 0/10.882; độ chính xác khi báo trên Teacher từ 64,4% lên 71,2%. Kết quả Giai đoạn 1 (mục 2) tính bằng bản cũ của luật, không chạy lại.
- 30 câu Teacher đúng mà vẫn bị báo đều là câu **đúng nhờ dữ liệu**: sai về nguyên tắc nhưng tình cờ cho đúng kết quả trên đồ thị này. Ví dụ: câu hỏi "currently" mà không lọc `end_year`, đúng chỉ vì sân đó chỉ từng có một đội; hoặc dùng thuộc tính `Person.end_year` không tồn tại. Khi lọc dữ liệu chưng cất, bỏ những câu này là có lợi, vì Student không nên học cách viết sai nguyên tắc.

*Tính nhất quán với dữ liệu (thẩm định, validation; 28/11/2026,* `src/ontology/validate_shacl_on_data.py`*):*
- Cách làm: mỗi lớp lấy ngẫu nhiên 200 thực thể từ Neo4j; mỗi thực thể lấy mọi thuộc tính và tối đa 20 cạnh ra, vào theo mỗi kiểu quan hệ; thêm cả kiểu quan hệ ngoài schema nếu có. Literal tạo theo kiểu thật của giá trị, không theo schema, để lệch kiểu hiện ra. Sau đó chạy pyshacl với shapes của đồ thị.
- Trước khi chạy, kiểm bộ kiểm bằng lỗi cài cố ý: thuộc tính không tồn tại, sai kiểu, thừa giá trị, đầu cuối sai lớp đều ra Violation; thiếu quan hệ bắt buộc ra Warning.
- Kết quả: **9.825 thực thể mẫu trên 11 đồ thị, 0 vi phạm mức Violation** (C1, C2, kiểu dữ liệu). 181 cảnh báo về bắt buộc hoặc bản số, đúng với bản chất của ngưỡng 95%. Cao nhất là `fromUniverse` của fictional_character: 27 cảnh báo trên khoảng 400 thực thể, tức 6,8%, so với tỷ lệ khoảng 5% đo trên toàn đồ thị.
- Hai lỗi phía công cụ được phát hiện và sửa nhờ bước này:
  - Shape phía đầu cuối đòi mọi nút trỏ tới thuộc cùng một lớp, sai khi nhiều lớp cùng trỏ vào qua một quan hệ (66 cảnh báo sai ở geography). Đã đổi sang `sh:qualifiedValueShape`, đếm riêng cho từng cặp lớp.
  - Lấy mẫu bằng `ORDER BY rand()` và gom cạnh bằng `collect()` làm Neo4j hết bộ nhớ với biology. Đã đổi sang lấy mẫu Bernoulli và truy vấn có `LIMIT` cho từng kiểu quan hệ.

**Tổng kết đánh giá ontology:** đầy đủ (7 câu hỏi năng lực, 99%); chính xác (0/10.882 báo nhầm trên gold, 71,2% khi báo trên lỗi Teacher); nhất quán (0 vi phạm trên 9.825 thực thể thật). Giới hạn: chỉ bắt được 10,2% câu Teacher sai, vì lỗi còn lại của Teacher là lỗi ngữ nghĩa nằm ngoài 4 ràng buộc.

### 3.5 Pipeline chưng cất và các nhánh so sánh

**Đề xuất đang thảo luận, CHƯA CHỐT (29/11/2026).** Thiết kế chính thức vẫn là phương án 27/11/2026 bên dưới. Đã đồng ý chạy bước A để có số liệu cho thảo luận.
- **Lý do:** Teacher mạnh gần như không vi phạm ontology. Chỉ 1,72% trong 28.348 ứng viên train bị bộ kiểm báo; bộ kiểm bắt 10,2% câu Teacher sai trên test. Vì vậy dùng ontology để **lọc** dữ liệu Teacher (nhánh S-onto như thiết kế dưới đây) gần như không đổi gì: chỉ khác khoảng 2% dữ liệu. Đây mới là kết luận về **một** cơ chế (lọc dữ liệu Teacher), chưa phải về vai trò của ontology trong toàn bộ quá trình chưng cất.
- **Một phương án đang cân nhắc:** dùng ontology để **sửa** câu Teacher trước khi chưng cất, thay vì chỉ bỏ câu. Gần nhất trong tài liệu là *Self-Correction Distillation* (AAAI 2026): Teacher sửa câu theo thông báo lỗi của bộ kiểm luật, Student học câu đã sửa. Nhưng bộ kiểm của bài đó chỉ kiểm cú pháp và lỗi thực thi. Đề tài thay bằng bộ kiểm ontology.
- **Ontology hạng nặng hơn, nhưng chỉ cho đồ thị train** (art, biology, soccer, terrorist_attack), xây theo lỗi Teacher thật trên train (câu hỏi năng lực lấy từ lỗi, bài 5.2):
  - bản số và tính duy nhất (lỗi thiếu DISTINCT; trên test chiếm 7,71 điểm);
  - từ vựng giá trị có kiểm soát (SKOS);
  - luật thời gian bằng SHACL-SPARQL, tái sử dụng OWL-Time.
- Tra tên thực thể trong đồ thị là **neo vào đồ thị (ABox), không phải ontology**: nếu dùng thì báo cáo tách riêng. Đồ thị test vẫn dùng ontology tự động, không chỉnh tay theo test.
- **Các bước dự kiến nếu chọn phương án này, có chốt chặn:**

| Bước | Việc | Chốt chặn |
|---|---|---|
| A | Chạy 5 ứng viên của Teacher trên đồ thị train, so với gold (gold chỉ để đo): EX, oracle@5, bỏ phiếu đa số, loại lỗi | |
| B | Xây ontology bản 2 cho đồ thị train theo bảng lỗi ở bước A; mỗi luật phải 0 báo nhầm trên gold | |
| C | Sửa ứng viên theo ontology, chạy lại, chọn theo đa số; đo tỷ lệ đúng của dữ liệu trước và sau khi sửa | **Chỉ train Student nếu dữ liệu tốt lên rõ** (khoảng 3 điểm trở lên) |
| D | Đo Student zero-shot: EX và tỷ lệ vi phạm | Quyết định có làm nhánh DPO theo ontology hay không |
| E | Chưng cất: S-exec, S-onto-repair, S-onto-repair kèm ghi chú, S-placebo (và nhánh DPO nếu D cho phép) | |

Thiết kế chính thức (27/11/2026):

**Khung lấy từ text-to-SQL:**
- **Chưng cất mức câu** (Kim & Rush 2016): Student học câu Cypher do Teacher sinh ra. Đây là cách duy nhất dùng được khi Teacher và Student khác bộ tách từ (Gemma khác Qwen). DistilCypherGPT và KID chưng cất theo logit, đòi hỏi Teacher và Student cùng họ.
- Sinh nhiều ứng viên, lọc, rồi SFT: OmniSQL, Distill-C, ExeSQL.
- **DPO** với cặp tốt/xấu: SENSE (ACL 2024: bỏ DPO giảm 1,9–2,6 điểm trên BIRD), ExeSQL, Yang và cộng sự 2026 (câu xấu sai chiều).

**Các bước:**
1. **Teacher sinh ứng viên** cho mỗi câu train: 1 lần greedy + 4 lần lấy mẫu (nhiệt độ 0,7).
2. **Xử lý trên máy, không dùng gold:** chuẩn hóa chuỗi; chạy trên Neo4j; tính V_O; tự sửa các lỗi sửa được (lật chiều, lọc khoảng thời gian), rồi kiểm lại.
3. **Dữ liệu SFT:** mỗi câu hỏi giữ 1 ứng viên chạy được, kết quả khác rỗng, V_O = 0, và có kết quả trùng với đa số các ứng viên hợp lệ. Câu hỏi không có ứng viên đạt thì bỏ.
4. **Cặp DPO:** câu tốt là câu ở bước 3. Câu xấu gồm:
   - ứng viên tự nhiên (của Teacher và của Student sau SFT) có V_O > 0;
   - bản sửa tối thiểu của câu tốt, vi phạm **đúng một** ràng buộc: đảo chiều (C1), đổi sang phần tử không tồn tại (C2), so bằng hoặc bỏ lọc khoảng thời gian (C3), đổi OPTIONAL MATCH thành MATCH (C4).
5. **Train Student:** SFT bằng LoRA (cấu hình khởi điểm theo Struct-SQL: rank 64, alpha 128, lr 1e-4; 2–3 epoch, dừng sớm theo EX trên dev). Sau đó DPO từ checkpoint SFT (beta khoảng 0,1, thêm NLL trên câu tốt để không quên cú pháp, giống tinh thần DPOP của Yang và cộng sự).
6. **Đánh giá:** chọn cấu hình trên dev, chạy test **một lần**.
7. **Mở rộng nếu còn thời gian:** GRPO với reward = kết quả trùng với đa số của Teacher, trừ λ × V_O. Chưa có bài nào dùng vi phạm ontology làm reward.

**Các nhánh** (cùng Student, cùng câu hỏi; hai yếu tố tách riêng):

| Nhánh | Dữ liệu SFT | Câu xấu cho DPO | Dựa trên |
|---|---|---|---|
| B0 | Không train (zero-shot) | – | Mốc dưới |
| S-gold | Cypher gold | – | SFT thông thường (Cypher-RI, Struct-SQL) |
| S-exec | Teacher, lọc "chạy được + đa số" | – | Distill-C, ExeSQL |
| **S-onto** | S-exec + lọc V_O = 0 | – | **Đề tài** |
| S-placebo | S-exec + lọc theo ontology bị xáo | – | Đối chứng |
| D-exec | Checkpoint S-onto | Ứng viên có kết quả khác đa số | SENSE, ExeSQL |
| D-dir | Checkpoint S-onto | Chỉ câu đảo chiều | Yang và cộng sự 2026 |
| D-small | Checkpoint S-onto | Câu sai do mô hình nhỏ hơn sinh (ví dụ Qwen3-0.6B), đã kiểm là sai | *Smaller Models, Better Rejects* (2026) |
| **D-onto** | Checkpoint S-onto | Vi phạm C1–C4 | **Đề tài** |
| D-placebo | Checkpoint S-onto | Vi phạm theo ontology bị xáo | Đối chứng |

Tham chiếu: Teacher (Gemma 4 31B) và các số công bố (Cypher-RI 69,59; SFT 7B 44,34).

**Giả thuyết (ghi trước khi chạy):**
- H1: S-onto > S-exec và S-onto > S-placebo (EX, ghép cặp, p < 0,05).
- H2: D-onto > D-dir, D-onto > D-exec, D-onto > D-placebo; tỷ lệ vi phạm của D-onto thấp nhất.
- H3: Student tốt nhất đạt hoặc vượt S-gold mà không dùng gold khi tạo dữ liệu.

### 3.6 Thước đo

| Thước đo | Vì sao |
|---|---|
| **EX** (chính) | Thước đo chính thức của CypherBench; Cypher-RI, CYQUARK, CypherSmith, CYGNET đều dùng, nên so được |
| PSJS | Cho điểm từng phần theo đồ thị con MATCH tìm ra; tách lỗi tìm sai chỗ với lỗi trả sai định dạng |
| Exec | Tỷ lệ chạy được; phản ánh lỗi cú pháp và lỗi chạy |
| **Tỷ lệ vi phạm ontology** (chung và theo C1–C4) | Đúng mục tiêu GR2: Student có "thấm" ràng buộc không. Bộ kiểm không báo nhầm trên gold nên số đo đáng tin |
| EX theo loại câu hỏi và theo đồ thị | Ràng buộc nhắm vào từng loại (thời gian, OPTIONAL); test chỉ có 60 câu thời gian nên phải xem riêng |
| Tỷ lệ giữ lại = EX Student / EX Teacher; số tham số; độ trễ và bộ nhớ khi chạy | Mục đích của chưng cất là nhỏ và nhanh mà vẫn giữ được chất lượng |
| Bootstrap ghép cặp 95%, McNemar, số câu thắng/thua | Các nhánh chạy trên cùng câu hỏi; chênh lệch dự kiến chỉ vài điểm |

**Không dùng BLEU hay exact match:** hai truy vấn viết khác nhau vẫn có thể cùng đúng. Neo4j ghi nhận exact match rất nhạy với khác biệt nhỏ; CypherSmith cho thấy cách so chuỗi kết quả quá chặt (EX-A 29,3) cho điểm thấp hơn nhiều so với EX (51,4) trên cùng mô hình.

### 3.7 Chạy ở đâu

| Việc | Ở đâu |
|---|---|
| Teacher sinh dữ liệu | 1 GPU 80 GB thuê theo giờ, vLLM bf16 |
| Chạy Cypher, tính V_O, chấm điểm | Máy cá nhân (Neo4j đã có 7 đồ thị test và 3 đồ thị train; cần nạp thêm biology) |
| SFT và DPO cho Student | Cùng GPU thuê (nhanh), hoặc Kaggle 2×T4 (miễn phí, chậm hơn) |
| Student sinh trên dev và test | vLLM trên GPU thuê, hoặc MLX trên máy |

Ước tính thô: khoảng 10–15 giờ GPU cho toàn bộ (Teacher 1–2 giờ, 8 lần train LoRA, các lần đánh giá). Chi phí phụ thuộc giá thuê tại thời điểm chạy.

**Đã chuẩn bị (27/11/2026):** `src/teacher_build_prompts.py` dựng 10.877 prompt (A 2.348, B 7.087 sau khi bỏ 5 câu trùng, C 1.442; sha256 ea012bb7c1f0dca3; 2.348 prompt test giống hệt Giai đoạn 1); `runpod/gen_teacher.py` (vLLM, ghi theo lô, chạy lại tự bỏ câu đã xong, tự dừng nếu prompt có hơn 1 token `<bos>`, dừng ở 3 token kết thúc của Gemma 4); `src/teacher_collect.py` (gom và kiểm định dạng); hướng dẫn `runpod/README.md`. Kiểm bằng bộ tách từ thật của Gemma 4: 1 token `<bos>`, prompt trung bình 758 token, dài nhất 1.089.

### 3.8 Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Teacher tái lập dưới 70% | Kiểm template chat, chạy bf16; nếu vẫn thấp thì báo thầy, dự phòng Gemma 4 26B-A4B |
| Teacher ít vi phạm nên bộ lọc ontology loại được ít câu | Báo tỷ lệ giữ lại; khi đó tác dụng chính nằm ở DPO với câu xấu nhắm theo ràng buộc |
| Chênh lệch tổng nhỏ vì test có ít câu thời gian | Báo EX theo loại câu hỏi và tỷ lệ vi phạm; dùng kiểm định ghép cặp |
| Teacher có thể đã thấy test CypherBench | Dữ liệu chưng cất chỉ từ câu train; điểm Teacher trên test chỉ để tham chiếu |
| Nạp biology (2,4 GB) thiếu bộ nhớ | Nạp từ host như đã làm với politics và movie |

### 3.9 Lịch 4 tuần

| Tuần | Việc | Đầu ra |
|---|---|---|
| 1 | Nạp biology; kiểm gold train; kiểm bộ kiểm trên gold biology; Teacher chạy test (tái lập 77,6) và sinh ứng viên cho train và dev | Điểm Teacher; bộ ứng viên |
| 2 | Tạo 4 bộ dữ liệu SFT; train 4 nhánh S-*; đánh giá trên dev | Checkpoint SFT tốt nhất |
| 3 | Tạo 4 bộ cặp DPO; train 4 nhánh D-*; đánh giá trên dev | Cấu hình cuối |
| 4 | Chạy test một lần; phân tích; viết báo cáo | Bảng kết quả, kiểm định |

### 3.10 Căn cứ từng bước, điểm mới, và mức sẵn sàng để viết bài báo

**Mỗi bước dựa trên bài nào, vì sao, và đề tài thay đổi gì:**

| Bước | Dựa trên | Vì sao chọn | Đề tài thay đổi gì |
|---|---|---|---|
| Benchmark, EX/PSJS/Exec | CypherBench (Feng và cộng sự, ACL 2025) | Test trên đồ thị chưa thấy; chấm bằng thực thi; mọi bài SOTA dùng | Thêm tỷ lệ vi phạm ontology theo từng ràng buộc; kiểm định ghép cặp |
| Teacher | CYGNET (arXiv 2606.04645), bảng 10 | Cùng prompt, cùng code chấm, 77,6% | Không đổi (theo yêu cầu của thầy) |
| Student | Struct-SQL (arXiv 2512.17053); *Small Models Struggle...* (ACL Findings 2025) | Có tiền lệ chưng cất; tránh Student quá nhỏ | Không đổi |
| Chưng cất mức câu | Kim & Rush (EMNLP 2016) | Teacher và Student khác bộ tách từ | Không đổi |
| Sinh nhiều ứng viên, chọn theo đa số | Self-consistency (Wang và cộng sự, ICLR 2023); OmniSQL (2025) | Chọn câu đáng tin mà không cần nhãn | Thêm điều kiện V_O = 0 |
| Lọc dữ liệu rồi SFT | Distill-C (2025); ExeSQL (EMNLP Findings 2025) | Baseline chuẩn: chỉ lọc "chạy được" | **Lọc bằng ontology thay cho gold** |
| DPO | DPO (Rafailov và cộng sự, NeurIPS 2023); SENSE (ACL 2024); ExeSQL | Đã chứng minh có ích cho sinh truy vấn | Câu xấu theo ontology, không cần gold |
| Câu xấu sai chiều | Yang và cộng sự (IPM 2026) | Bài Text-to-Cypher gần nhất dùng câu xấu theo ràng buộc | **Mở rộng từ 1 ràng buộc schema lên 4 ràng buộc, trong đó 2 ràng buộc ngoài schema** |
| Chọn câu xấu | *Smaller Models, Better Rejects* (arXiv 2609.38987) | Cách chọn câu xấu ảnh hưởng mạnh | **Câu xấu sửa tối thiểu, vi phạm đúng 1 ràng buộc** |
| Thêm NLL vào DPO | Iterative RPO (Pang và cộng sự, NeurIPS 2024); DPOP (Pal và cộng sự 2024), Yang và cộng sự dùng | Tránh quên cú pháp | Không đổi |
| Xây ontology | Ontology Development 101 (Noy & McGuinness 2001); câu hỏi năng lực (Grüninger & Fox 1995); OWL 2; SHACL (W3C 2017) | Phương pháp chuẩn của môn KG | **Biên dịch ontology thành ràng buộc trên câu truy vấn, dùng khi train** |
| Chọn nguồn ontology | *What Does an Ontology Catch?* (arXiv 2610.37809) | So nguồn ontology cho bộ kiểm lúc chạy | **Đưa so sánh nguồn sang lúc train** |
| Đối chứng placebo | Min và cộng sự (EMNLP 2022) dùng nhãn ngẫu nhiên làm đối chứng | Tách tác dụng của nội dung khỏi hình thức | Xáo sự kiện ontology, giữ luật |
| Kiểm định | Bootstrap ghép cặp (Koehn, EMNLP 2004); McNemar (Dietterich 1998) | So trên cùng câu hỏi | Không đổi |

**Điểm mới so với các bài gần nhất:**

| Bài | Ràng buộc gì | Dùng ở đâu | Cần gold | Đồ thị chưa thấy |
|---|---|---|---|---|
| DistilCypherGPT (DMKD 2025) | Không | Chưng cất theo logit | Có | Không |
| Yang và cộng sự (IPM 2026) | Chiều quan hệ (schema) | DPO | Có (template) | Không |
| SENSE (ACL 2024) | Không (đúng/sai theo gold) | DPO | Có | Có (Spider/BIRD) |
| Reasoning-SQL (COLM 2025) | Schema linking | Reward GRPO | Có | Có |
| STRuCT-LLM (ICLR 2026) | Khoảng cách sửa đồ thị | Reward GRPO | Có | Có |
| *What Does an Ontology Catch?* (2026) | Ontology (3 nguồn) | Kiểm lúc chạy | Không | Không áp dụng |
| **Đề tài** | **Ontology: chiều/kiểu, tồn tại, thời gian, bắt buộc** | **Lọc dữ liệu + câu xấu cho DPO** | **Không** | **Có** |

Khung SFT + DPO tự nó **không mới**. Điểm mới nằm ở:
1. Ràng buộc mức ontology (ngoài schema) được dùng khi train.
2. Không cần gold khi tạo dữ liệu.
3. Câu xấu sửa tối thiểu, mỗi câu vi phạm đúng một ràng buộc.
4. So sánh nguồn ontology lúc train.

**Đủ để viết bài báo chưa:**

| Đã có | Cần thêm cho bài báo |
|---|---|
| Hạ tầng CypherBench, code chấm chính thức | Kết quả các nhánh S-* và D-* có ý nghĩa thống kê |
| Bộ kiểm 0 báo nhầm trên 8.590 câu gold | Ablation bỏ từng ràng buộc C1–C4 |
| Bằng chứng nhân quả ở Giai đoạn 1 (+3,83, 90/0) | So sánh nguồn ontology khi train (chú thích tay, từ dữ liệu, LLM sinh) |
| Kế hoạch Teacher, Student, chưng cất | Thêm 1 Student khác họ để chứng minh không phụ thuộc mô hình |
| | Nếu có thời gian: benchmark thứ hai có ontology chuyên ngành, ví dụ bio2C (đồ thị RNA-KG xây trên ontology) |

### 3.11 Rà soát tài liệu lần 2 (29/11/2026): đề tài đứng ở đâu

Mục đích: kiểm xem các điểm định nhận là mới đã có ai làm chưa, trước khi viết phần đóng góp. Tìm trên web (arXiv, ACL Anthology, ICML, PMLR) với các từ khóa: chưng cất Text-to-Cypher, suy luận có cấu trúc, ràng buộc ontology hoặc SHACL khi fine-tune, sửa lỗi Cypher. Chưa phải rà soát hệ thống; có thể còn sót bài.

**Bài mới tìm được, xếp theo mức gần với đề tài:**

| Bài | Làm gì | Có train Student nhỏ | Dùng ontology | Liên quan đến đề tài |
|---|---|---|---|---|
| CypherGuard (arXiv 2610.41755, 2026) | Sửa câu lúc chạy, 3 tầng (luật rút từ lỗi trên train, sửa schema tất định, vòng chạy lại); 8 họ lỗi gồm chiều, gộp/DISTINCT, giá trị literal, khoảng thời gian | Không (chỉ suy luận, gpt-5.4-mini, claude-sonnet-4.6) | Không (chỉ schema và dữ liệu) | CypherBench test **88,50**. Kiểm và sửa lúc chạy đã được làm rất mạnh, nên **không nhận làm điểm mới** |
| CyDRA (ICML 2026) | Phân loại lỗi 11 nhóm (có nhóm khử trùng) bằng so với gold trên train, rồi viết thành prompt cố định | Không | Không | +8,92 EX trên 7 đồ thị test CypherBench. Phân tích lỗi lặp dòng **không mới** |
| Ozsoy (arXiv 2605.10318, 2026) | Lọc ứng viên theo ngữ pháp rồi theo schema lúc chạy | Không | Không | Lọc theo chiều quan hệ tăng khoảng 0,06 nhưng tăng câu rỗng. C1 lúc chạy **không mới** |
| Struct-SQL (PMLR 318, 2026) | Chưng cất kế hoạch có cấu trúc (theo kế hoạch thực thi) xuống Qwen3-4B cho SQL | Có | Không | Gần nhất về **cách** chưng cất; chưa làm cho Cypher, nội dung kế hoạch không phải ontology |
| Li và cộng sự (EMNLP Findings 2025) | Chưng cất CoT dài: đổi **nội dung** (số sai, đáp án sai) gần như không ảnh hưởng; đổi **cấu trúc** mới ảnh hưởng | Có (32B) | Không | **Bằng chứng ngược**: nội dung có thể không quan trọng. Lý do bắt buộc có nhánh placebo |
| Yang và cộng sự (IPM 2026, Aalto) | SFT + DPO, dữ liệu sinh theo template, câu xấu sai chiều | Có | Không (schema) | Đã có trong 3.10; chưa đọc được toàn văn |
| CYQUARK (arXiv 2606.14325), CypherSmith (Zhang và cộng sự 2026), SyntheT2C (COLING 2025), Cypher-RI (NeurIPS 2025) | Sinh dữ liệu tổng hợp hoặc RL để train mô hình nhỏ | Có | Không | Cách train Student cho Cypher; không có suy luận theo ontology |
| QRAKEN (arXiv 2610.08095), Chase & Backchase (arXiv 2605.00845) | Không train; tóm đồ thị vào prompt, kiểm mẫu bộ ba theo dữ liệu | Không | Có (RDF, SPARQL) | Ontology chỉ dùng lúc chạy |
| FIRESPARQL (arXiv 2508.10467) | Fine-tune LoRA cho SPARQL | Có | Không | Tự nêu "giám sát yếu từ ontology" là việc tương lai |

**Kết luận rà soát:**
1. **Không còn là điểm mới:** kiểm và sửa câu lúc chạy theo schema (CypherGuard, Ozsoy, CYGNET); phân tích lỗi lặp dòng (CyDRA); câu xấu sai chiều cho DPO (Yang và cộng sự). Các phần này giữ làm thành phần phụ, có trích dẫn.
2. **Chưa thấy bài nào làm:** chưng cất xuống Student nhỏ cho Text-to-Cypher mà phần Student học có chứa tri thức ontology (domain/range, thời gian, bắt buộc, bản số), kèm đối chứng placebo để tách tác dụng của nội dung ontology.
3. **Có một câu hỏi nghiên cứu rõ:** ở Giai đoạn 1 (mục 2.4), ontology đọc qua prompt **không có tác dụng** (C − D = 0 trên cả hai backend). Li và cộng sự (2025) cũng thấy nội dung suy luận ít quan trọng hơn cấu trúc. Câu hỏi là: khi Student được **train** để dùng tri thức ontology, nội dung ontology có tạo khác biệt không. Kết quả nào cũng có giá trị, nhưng kết quả dương mạnh hơn nhiều.
4. **Vị trí so với SOTA:** CypherGuard đạt 88,50 bằng mô hình lớn lúc chạy; Cypher-RI 69,59. Đề tài không cạnh tranh SOTA mà là thí nghiệm có đối chứng về vai trò của ontology khi chưng cất, so trên cùng dữ liệu và cùng Student.

**Cách phát biểu đóng góp (đang thảo luận, chưa chốt; phụ thuộc kết quả chạy thử S-exec so với S-onto-plan):**
1. Phát hiện: khoảng cách Teacher và Student chủ yếu là lỗi ontology (vi phạm 1,9% so với 26,8%; bộ kiểm báo 36,4% câu sai của Student, 0,48% câu đúng), trong khi lỗi của Teacher phần lớn không phải lỗi ontology.
2. Phương pháp: kế hoạch suy luận theo ontology, sinh tất định từ câu của Teacher và OWL/SHACL.
3. Bằng chứng: đối chứng placebo trên đồ thị chưa thấy.
4. Tài nguyên: OWL và SHACL cho 11 đồ thị CypherBench, đã đánh giá.

Việc còn phải làm trước khi viết: đọc toàn văn Yang và cộng sự (IPM 2026) và CypherSmith để chắc hai bài này không có suy luận theo ontology.

**Hướng cho bài tạp chí Q1 (30/11/2026):**

Trọng tâm (đã chốt 30/11): **đề xuất một khung chưng cất có ràng buộc ontology để Student nhỏ đạt độ chính xác (EX) cao**. Ontology là công cụ; mục tiêu là EX. Câu hỏi "Student có thật sự dùng ontology không" chỉ là phân tích phụ, dùng để chứng minh phần tăng là nhờ ontology.

Thiết kế khung (đang thảo luận, chưa chốt): ontology tham gia cả 3 chặng của chưng cất, mỗi chặng nhắm vào một loại lỗi đã đo được.
1. Chặng dữ liệu: sửa và lọc dữ liệu Teacher bằng ontology.
2. Chặng train:
   - SFT với kế hoạch theo ontology;
   - DPO với cặp đối nghịch theo ontology.
3. Chặng chạy: kiểm kế hoạch và câu theo OWL/SHACL, rồi sửa hoặc sinh lại.

Bằng chứng cần có:
- EX hơn S-exec và S-plan (Struct-SQL cho Cypher) có ý nghĩa thống kê;
- ablation từng chặng và từng ràng buộc;
- placebo ontology;
- 2 họ Student;
- 2 benchmark.

### 3.12 Bước 1 (30/11/2026): bộ sinh kế hoạch theo ontology và tác dụng của việc sửa dữ liệu bằng ontology

**a) Bộ sinh kế hoạch** (`src/onto_plan.py`; cách làm theo Struct-SQL, nội dung là dữ kiện ontology C1–C5).

Kế hoạch sinh tất định từ câu Cypher của Teacher và ontology, không gọi thêm mô hình. Có 3 chế độ ứng với 3 nhánh:
- `onto`: có dữ kiện ontology;
- `plain`: chỉ mẫu quan hệ, điều kiện lọc và kiểu trả về;
- `placebo`: dữ kiện ontology bị xáo giữa các quan hệ.

Thêm thẻ ontology đưa vào prompt cả lúc train và lúc chạy, vì C3–C5 không có trong schema của prompt gốc.

Ví dụ (soccer, "sân nhà của S.L. Benfica năm 1913"):
```
Plan:
Relations:
- (:Club)-[:hasHomeVenue]->(:Venue), written as ontology: valid-time end_year/start_year; optional for Club (29% have it); each Club -> one Venue; each Venue <- many Club
Time: question asks a specific year; filter r.start_year <= 1913 AND (r.end_year >= 1913 OR r.end_year IS NULL)
Duplicates: none needed
Return: values
```

Kiểm trên 5.823 câu đúng của Teacher (train cộng dev):

| Đồ thị | Số câu | Quan hệ không có trong ontology | Viết ngược chiều | Token kế hoạch onto / plain / placebo | Token Cypher | Token thẻ ontology |
|---|---:|---:|---:|---|---:|---:|
| art | 1.832 | 1 | 0 | 86 / 27 / 86 | 44 | 328 |
| biology | 1.528 | 0 | 0 | 91 / 28 / 91 | 47 | 213 |
| soccer | 1.202 | 1 | 0 | 71 / 22 / 72 | 43 | 192 |
| terrorist_attack | 1.261 | 0 | 0 | 89 / 28 / 89 | 46 | 186 |

Nhận xét:
- Kế hoạch `onto` và `placebo` dài bằng nhau, nên placebo kiểm soát được độ dài.
- Kế hoạch `plain` ngắn hơn khoảng 3 lần. Đây là khác biệt cần nêu khi so S-plan với S-onto-plan.
- Câu trả lời của Student dài thêm khoảng 2 lần (kế hoạch khoảng 85 token, Cypher khoảng 45 token).

**b) Tác dụng của việc sửa câu bằng ontology** (`src/repair_eval.py`).

Cách đo:
- Áp luật sửa tự động lên câu greedy rồi chạy lại trên Neo4j.
- Gold chỉ dùng để đo; việc sửa không cần gold.
- `c5` là chỉ luật bản số (thêm `WITH DISTINCT` theo nút trả về).
- `all` là mọi luật sửa tự động của bộ kiểm.

| Nguồn | Luật | Số câu | EX trước | EX sau | Tăng | Câu bị sửa | Sai thành đúng | Đúng thành sai |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher (train cộng dev) | c5 | 8.529 | 68,27 | 72,90 | +4,63 | 1.506 | 396 | 1 |
| Teacher (train cộng dev) | all | 8.529 | 68,27 | 73,04 | +4,77 | 1.514 | 416 | 9 |
| Student chưa train | c5 | 8.529 | 26,74 | 29,41 | +2,66 | 1.724 | 227 | 0 |
| Student chưa train | all | 8.529 | 26,74 | 32,17 | +5,43 | 2.138 | 464 | 1 |

Theo từng đồ thị, Teacher với `c5`:
- soccer: 65,75 lên 74,07;
- art: 61,66 lên 67,45;
- biology: 66,78 lên 68,97;
- terrorist_attack (dev): 87,45 lên 88,90.

Diễn giải:
1. **Chặng dữ liệu có tác dụng rõ.** Sửa bằng ontology, không cần gold, cứu thêm 396–416 câu đúng cho dữ liệu chưng cất, và gần như không làm hỏng câu đúng (1–9 câu).
2. Với Student chưa train, các luật C1–C4 cứu thêm nhiều (từ +2,66 lên +5,43), đúng với việc lỗi của Student chủ yếu là lỗi ontology. Đây là căn cứ cho chặng chạy.
3. **Giới hạn:** luật C5 được viết và chỉnh trên chính các đồ thị train và dev này, nên phần tăng trên dev có thể lạc quan. Tác dụng thật lúc chạy chỉ xác nhận được trên test, chạy một lần ở cuối.

Kết quả gốc:
- `results/cypherbench/teacher/gemma-4-31b-it/train_exec/repair/`
- `results/cypherbench/student/qwen3-4b-instruct-2507/zero_shot_exec/repair/`

### 3.13 Chuẩn bị chạy thử chưng cất (30/11/2026)

**Dữ liệu SFT** (`src/build_sft_data.py`). Chỉ dùng 3 đồ thị train; dev terrorist_attack chỉ dùng để chấm.

Cách chọn câu, không dùng gold:
- giữ câu hỏi nếu ít nhất 3 trong 5 ứng viên của Teacher cho cùng kết quả (chạy được, không rỗng);
- lấy ứng viên đầu tiên có kết quả đó;
- sửa bằng bộ kiểm ontology.

| Đồ thị | Câu train | Giữ lại | Tỷ lệ đúng trong số giữ (trước khi sửa, đo bằng gold) | Câu được ontology sửa |
|---|---:|---:|---:|---:|
| art | 2.971 | 2.416 | 75,62 | 340 |
| biology | 2.288 | 1.800 | 85,00 | 302 |
| soccer | 1.828 | 1.589 | 75,58 | 565 |
| Tổng | 7.087 | 5.805 | 78,52 | 1.207 |

Bốn nhánh dùng cùng 5.805 câu và cùng câu Cypher đích; chỉ khác prompt và phần kế hoạch:

| Nhánh | Prompt | Đích |
|---|---|---|
| exec | Prompt gốc CypherBench | Cypher |
| plain_plan | Yêu cầu kế hoạch | Kế hoạch không ontology, rồi Cypher |
| onto_plan | Yêu cầu kế hoạch, thẻ ontology | Kế hoạch ontology, rồi Cypher |
| placebo_plan | Yêu cầu kế hoạch, thẻ ontology xáo | Kế hoạch ontology xáo, rồi Cypher |

**Train** (`runpod/train_student.py`):
- LoRA bf16, rank 64, alpha 128, lr 1e-4, 2 epoch (cấu hình của Struct-SQL);
- loss chỉ tính trên phần đích;
- token của prompt lúc train khớp với prompt mà vLLM dựng lúc chấm.

Đã chạy thử trên máy (mô hình 1,5B, 24 câu): loss 1,40 xuống 0,30; lưu adapter và mô hình gộp được.

**Chạy thử trên GPU** (`runpod/pilot.sh`, hướng dẫn trong `runpod/README.md`): train S-exec và S-onto-plan, sinh câu trên dev, chấm trên máy. Chấm cả trước và sau bước sửa bằng ontology lúc chạy.

Tiêu chí đọc kết quả (đặt trước khi chạy):
- S-onto-plan hơn S-exec trên dev, có ý nghĩa thống kê (McNemar, bootstrap ghép cặp): làm đủ 4 nhánh;
- không hơn: xem lại thiết kế kế hoạch trước khi tốn thêm GPU.

### 3.14 Kết quả chạy thử, nhánh S-exec (30/11/2026)

**Cấu hình:**
- GPU A40 48 GB trên RunPod;
- train 240 bước (2 epoch), 6.810 giây, khoảng 1.150 token/giây;
- loss cuối 0,0065.

**Kết quả trên dev terrorist_attack** (1.442 câu, đồ thị không có trong dữ liệu train; mọi câu trả lời có dòng Cypher):

| Mô hình | EX dev |
|---|---:|
| Student chưa train (Qwen3-4B) | 29,40 |
| **S-exec** (SFT trên 5.805 câu Teacher đã lọc và sửa bằng ontology) | **79,82** |
| S-exec, sau đó sửa bằng ontology lúc chạy (chỉ C5) | 80,72 |
| **S-exec, sau đó sửa bằng ontology lúc chạy (C1–C5)** | **87,79** |
| Teacher Gemma 4 31B | 87,45 |

Khi sửa bằng ontology lúc chạy (C1–C5):
- sửa 182 câu: 115 câu sai thành đúng, 0 câu đúng thành sai;
- luật chiều quan hệ (C1) áp lên 123 câu, luật bản số (C5) áp lên 68 câu.

Diễn giải:
- Sau SFT, Student vẫn hay viết ngược chiều quan hệ trên đồ thị chưa thấy. Đây đúng là chỗ kế hoạch theo ontology nhắm tới.
- Student 4B cộng ontology lúc chạy ngang Teacher 31B trên dev.

Lỗi còn lại của S-exec (291 câu sai), theo loại:

| Loại lỗi | Số câu |
|---|---:|
| Kết quả rỗng | 191 |
| Lỗi chạy | 27 |
| Khác | 27 |
| Đúng tập nhưng lặp dòng | 20 |
| Sai số cột | 17 |
| Tập con | 5 |
| Tập cha | 4 |

Chưa kết luận về kế hoạch theo ontology; chờ nhánh S-onto-plan.

### 3.15 Kết quả chạy thử, nhánh S-onto-plan, và các sửa đổi (30/11/2026)

**Cấu hình:**
- train 385 bước, 11.105 giây trên A40; loss cuối 0,012;
- 1.442/1.442 câu trả lời đúng khuôn "Plan … Cypher";
- adapter của cả hai nhánh lưu ở HuggingFace, repo riêng tư `t2c-pilot-adapters`.

**So ghép cặp trên dev** (`src/pilot_compare.py`; sửa lúc chạy dùng bộ kiểm có luật C4 sửa được, xem dưới):

| | S-exec | S-onto-plan | Khác biệt (CI 95%) | Thắng / thua | McNemar p |
|---|---:|---:|---|---|---:|
| EX, không sửa | 79,82 | 80,65 | +0,83 [−1,18; 2,91] | 119 / 107 | 0,46 |
| EX, sửa bằng ontology lúc chạy | 88,07 | 86,75 | −1,32 [−2,98; 0,35] | 64 / 83 | 0,14 |

Kết quả: chưa có khác biệt có ý nghĩa thống kê.

**Kế hoạch theo ontology làm đúng phần nó nhắm tới.** Số câu vi phạm ontology giảm từ 209 xuống 111:

| Loại | S-exec | S-onto-plan |
|---|---:|---:|
| Sai chiều quan hệ (C1) | 123 | 32 |
| Lỗi chạy | 27 | 8 |

**Nhưng kế hoạch v1 gây ra hai lỗi mới.** Phân tích 107 câu mà S-onto-plan thua:
1. **Bỏ mất OPTIONAL MATCH** ở câu "liệt kê X và đếm Y của mỗi X": 38 câu (loại lỗi tập con tăng từ 5 lên 46). Kế hoạch v1 chỉ đánh dấu OPTIONAL khi câu dùng nó, không nêu thành một quyết định.
2. **Chép sai tên thực thể hoặc nhãn**: ví dụ "Nice attack 2016" thay cho "2016 Nice attack", lọc theo ngày thay cho tên, `:Person` thay cho `:Terrorist`. Câu rỗng tăng ở các câu này. Kế hoạch v1 không ghi lại giá trị cố định.

**Sửa đổi đã làm** (miễn phí, trên máy):

a) Luật C4 (O_OPTIONAL) nay **sửa tự động**: chuyển mẫu một bước sang OPTIONAL MATCH, chỉ khi an toàn.
- Gold: 0/10.882 câu bị báo.
- Trên Teacher (8.529 câu): sửa thêm câu đúng, không làm hỏng câu đúng nào mới.

Bảng 3.12 cập nhật với bộ kiểm mới (`all`):

| Nguồn | EX trước | EX sau | Câu đúng thành sai |
|---|---:|---:|---:|
| Teacher, soccer | 65,75 | 74,95 | 8 |
| Teacher, art | 61,66 | 67,59 | 0 |
| Teacher, biology | 66,78 | 69,49 | 1 |
| Teacher, terrorist_attack (dev) | 87,45 | **91,33** | 0 |
| Teacher, tổng (8.529 câu) | 68,27 | **73,69** | 9 |

b) **Kế hoạch v2** (`src/onto_plan.py`) thêm hai dòng:
- `Entities`: nhãn và giá trị cố định chép nguyên văn từ câu;
- `Optional`: quyết định OPTIONAL MATCH; bản `onto` kèm tỷ lệ tham gia.

Năm nằm trong tên riêng (ví dụ "1993 World Trade Center bombing") không còn bị hiểu là câu hỏi theo năm.

Dữ liệu dựng lại: 5.805 câu, ontology sửa 1.245 câu. Độ dài đích:

| Nhánh | Token |
|---|---:|
| exec | 46 |
| plain_plan | 100 |
| onto_plan | 160 |
| placebo_plan | 160 |

**Việc tiếp theo (đề xuất):** train lại S-onto-plan với kế hoạch v2, khoảng 3,2 giờ trên A40, khoảng 1,9 USD. So với S-exec hiện có; dữ liệu exec chỉ khác 38 câu nhờ luật C4. Bản chạy đủ sẽ train lại mọi nhánh trên cùng một bộ dữ liệu cuối.

### 3.16 Kế hoạch v2: không tốt hơn; đánh giá lại hướng "kế hoạch theo ontology" (01/12/2026)

**Cấu hình S-onto-plan v2:**
- 394 bước, 10.178 giây trên A40, loss cuối 0,004;
- `--micro_tokens 4096` vì kế hoạch dài hơn làm thiếu bộ nhớ ở 8192; số token mỗi bước cập nhật không đổi.

**Kết quả trên dev** (so ghép cặp với S-exec):

| Nhánh | EX, không sửa | EX, sửa bằng ontology lúc chạy | Khác S-exec (sửa) | McNemar p |
|---|---:|---:|---|---:|
| S-exec | 79,82 | **88,07** | | |
| S-onto-plan v1 | 80,65 | 86,75 | −1,32 [−2,98; 0,35] | 0,14 |
| S-onto-plan v2 | 79,13 | 83,22 | −4,85 [−6,80; −2,91] | 9,5e-7 |

**Nguyên nhân chính: câu Cypher không khớp với kế hoạch của chính Student.**
- 73 câu dùng nhãn không có trong kế hoạch; 64 câu trong số đó sai.
- 111 câu thêm một bước thừa `(:Target)<-[:targets]-` mà kế hoạch không có:

| Nhánh | Câu có bước này | Trong đó sai |
|---|---:|---:|
| S-exec | 72 | 10 |
| S-onto-plan v1 | 68 | 22 |
| S-onto-plan v2 | 111 | 42 |

- Dòng `Entities` của v2 đôi khi gán sai nhãn, ví dụ `Target {name: 'Collierville Kroger shooting'}` hay `Event {...}`, rồi câu Cypher làm theo nhãn sai đó.

**Đánh giá:**
- Hai lần thử (v1, v2) đều không hơn S-exec, đúng với cảnh báo đã nêu: Giai đoạn 1 (ontology trong prompt: 0 tác dụng) và Li và cộng sự 2025.
- Kế hoạch giúp giảm lỗi chiều quan hệ ở v1, nhưng sinh lỗi mới vì Student nhỏ không giữ được độ khớp giữa kế hoạch dài và câu truy vấn.
- Ngược lại, hai chặng ontology còn lại cho kết quả rõ và ổn định:
  - **chặng dữ liệu:** dữ liệu Teacher từ 68,27 lên 73,69, không cần gold;
  - **chặng chạy:** S-exec từ 79,82 lên 88,07, không câu đúng nào bị hỏng; Student 4B ngang Teacher 31B (87,45).

**Đề xuất (đang thảo luận, chưa chốt):** dừng hướng kế hoạch theo ontology làm đóng góp chính. Khung còn 3 chặng:
1. sửa dữ liệu bằng ontology;
2. DPO với câu xấu vi phạm ontology (thay cho kế hoạch, nhắm vào 123 câu sai chiều còn lại của S-exec);
3. sửa bằng ontology lúc chạy.

Bằng chứng cần thêm:
- S-exec train trên dữ liệu chưa sửa (tách tác dụng chặng 1);
- ontology placebo cho chặng 3 (tách tầng schema C1–C2 với tầng ngữ nghĩa C3–C5);
- ablation từng luật;
- DPO.

Kết quả kế hoạch v1 và v2 vẫn giữ trong bài như một kết quả âm có phân tích nguyên nhân.

### 3.17 Ablation bước sửa bằng ontology và ontology placebo (01/12/2026)

`src/repair_ablation.py`. Mỗi cấu hình chỉ cho các luật sửa của một số ràng buộc hoạt động.
- Ánh xạ ràng buộc sang luật:
  - C1: S_DIRECTION;
  - C2: S_REL_TYPE;
  - C3: các luật O_TIME;
  - C4: O_OPTIONAL;
  - C5: O_CARDINALITY.
- Placebo: dữ kiện ontology bị xáo giữa các quan hệ, schema giữ nguyên.
- Ký hiệu trong ngoặc: (sai thành đúng / đúng thành sai).

| Cấu hình | S-exec, dev | Teacher, dev | Teacher, soccer | Teacher, art | Teacher, biology | Teacher, tổng 8.529 câu |
|---|---|---|---|---|---|---|
| Không sửa | 79,82 | 87,45 | 65,75 | 61,66 | 66,78 | 68,27 |
| Chỉ C1 | **86,89** (102/0) | 87,45 | 65,75 | 61,66 | 66,78 | 68,27 |
| Chỉ C2 | 79,82 | 87,45 | 65,75 | 61,66 | 66,78 | 68,27 |
| Chỉ C3 | 79,82 | 87,45 | 66,74 (26/8) | 61,66 | 66,78 | 68,48 (26/8) |
| Chỉ C4 | 80,10 (4/0) | 89,88 (35/0) | 65,97 (4/0) | 61,80 (4/0) | 67,31 (12/0) | 68,92 (55/0) |
| Chỉ C5 | 80,72 (13/0) | 88,90 (21/0) | 74,07 (152/0) | 67,45 (172/0) | 68,97 (51/1) | **72,90** (396/1) |
| Tất cả trừ C1 | 81,00 | 91,33 | 74,95 | 67,59 | 69,49 | 73,69 |
| Tất cả trừ C3 | 88,07 | 91,33 | 74,29 | 67,59 | 69,49 | 73,55 |
| Tất cả trừ C4 | 87,79 | 88,90 | 74,73 | 67,45 | 68,97 | 73,04 |
| Tất cả trừ C5 | 87,17 | 89,88 | 66,96 | 61,80 | 67,31 | 69,13 |
| **Tất cả** | **88,07** (119/0) | **91,33** (56/0) | 74,95 (176/8) | 67,59 (176/0) | 69,49 (63/1) | **73,69** (471/9) |
| Placebo, tất cả | 87,73 (114/0) | 89,53 (30/0) | 69,91 (87/11) | 67,35 (169/0) | 69,45 (62/1) | 72,21 (348/12) |
| Placebo, chỉ C3 | 79,82 | 87,45 | 65,15 (0/11) | 61,66 | 66,78 | 68,14 (0/11) |
| Placebo, chỉ C4 | 79,82 | 88,77 (19/0) | 65,97 | 61,80 | 67,31 | 68,73 (39/0) |
| Placebo, chỉ C5 | 80,65 (12/0) | 88,21 (11/0) | 70,30 (83/0) | 67,22 (165/0) | 68,92 (50/1) | 71,88 (309/1) |

**Diễn giải:**
1. **Hai nguồn có lỗi khác nhau, nên cần các ràng buộc khác nhau.**
   - Student: phần tăng gần hết từ C1 (chiều quan hệ, tầng schema): +7,07 trên +8,25.
   - Teacher: C1 không đóng góp (Teacher không sai chiều). Phần tăng chủ yếu từ C5 (bản số, tầng ontology): +4,63 trên +5,42. Ngoài ra C4 (+2,43 trên dev) và C3 (+0,99 trên soccer, có 8 câu bị hỏng).
2. **Placebo làm giảm phần tăng ở tầng ontology, nhưng không làm mất hết.**
   - Teacher tổng: +5,42 với ontology thật, +3,94 với placebo. Số câu được cứu giảm từ 471 xuống 348; số câu bị hỏng tăng từ 9 lên 12.
   - C3 phụ thuộc hoàn toàn vào dữ kiện đúng: với placebo, không cứu được câu nào và làm hỏng 11 câu.
   - C4 với placebo còn cứu 39 trên 55 câu.
   - C5 với placebo vẫn còn phần lớn tác dụng: 309 trên 396 câu. Lý do: phần lớn quan hệ có bản số "nhiều", nên xáo vẫn giữ "nhiều" ở đa số quan hệ. Placebo này yếu với C5. Cần thêm một placebo đảo ngược bản số (một thành nhiều) để kiểm chặt hơn.
   - Với Student, placebo gần như không đổi kết quả (88,07 so với 87,73), vì phần tăng nằm ở C1, mà C1 thuộc schema nên không bị xáo.
3. **Hệ quả cho cách viết bài:** phải nói rõ hai tầng.
   - Với Student, ràng buộc tầng schema (C1) đóng góp chính lúc chạy.
   - Với dữ liệu Teacher, ràng buộc tầng ontology (C5, C4, C3) đóng góp chính.
   - Không được trình bày toàn bộ +8,25 của Student là nhờ tri thức ontology ngữ nghĩa.

**Đối chứng chặt hơn: ontology đảo ngược** (`Ontology(invert=True)`).
- Đảo dữ kiện C4 và C5 của mọi quan hệ: bản số một thành nhiều và ngược lại; bắt buộc thành tùy chọn và ngược lại.
- Schema và dữ kiện thời gian giữ nguyên.

| Ontology dùng khi sửa | S-exec, dev | Teacher, dev | Teacher, soccer | Teacher, art | Teacher, biology | Teacher, tổng |
|---|---|---|---|---|---|---|
| Thật, tất cả luật | 88,07 (119/0) | 91,33 (56/0) | 74,95 (176/8) | 67,59 (176/0) | 69,49 (63/1) | **73,69** (471/9) |
| Xáo, tất cả luật | 87,73 (114/0) | 89,53 (30/0) | 69,91 (87/11) | 67,35 (169/0) | 69,45 (62/1) | 72,21 (348/12) |
| **Đảo ngược, tất cả luật** | 86,89 (102/0) | 87,59 (2/0) | 73,74 (154/8) | 62,13 (14/0) | 67,05 (7/1) | **70,24** (177/9) |
| Thật, chỉ C4 | 80,10 | 89,88 | 65,97 | 61,80 | 67,31 | 68,92 (55/0) |
| Đảo ngược, chỉ C4 | 79,82 | 87,45 | 65,75 | 61,66 | 66,78 | 68,27 (0/0) |
| Thật, chỉ C5 | 80,72 | 88,90 | 74,07 | 67,45 | 68,97 | 72,90 (396/1) |
| Đảo ngược, chỉ C5 | 79,82 | 87,59 | 73,09 | 62,13 | 67,05 | 70,10 (157/1) |

Kết luận:
- Với dữ liệu Teacher, phần tăng từ ontology thật là +5,42; ontology đảo ngược chỉ còn +1,97.
- C4 đảo ngược không cứu được câu nào.
- C5 đảo ngược giảm từ 396 xuống 157 câu được cứu. Phần còn lại gần hết ở soccer, nơi luật C5 dựa vào dữ kiện khoảng thời gian (cùng một cặp nút có nhiều cạnh), không bị đảo.
- **Dữ kiện ontology đúng là nguyên nhân của phần lớn phần tăng ở chặng dữ liệu.**
- Với Student, kết quả gần như không đổi (86,89), vì phần tăng của Student nằm ở C1 (schema).

**Kiểm định thống kê và sửa luật C3** (01/12/2026; `src/ablation_stats.py`, kết quả `results/cypherbench/ablation/stats.json`).
- Ghép cặp trên cùng câu hỏi.
- Khoảng tin cậy 95% bằng bootstrap: hiệu từng câu chỉ nhận −1, 0, 1, nên lấy mẫu đa thức (tương đương bootstrap thường).
- McNemar chính xác hai phía.

*Sửa luật C3 (O_TIME_MISSING).* Luật cũ làm hỏng 8 câu Teacher đúng ở soccer. Cả 8 do năm trong câu hỏi không phải điều kiện thời gian của quan hệ:
- 7 câu: năm nằm trong tên câu lạc bộ, như "Bologna F.C. 1909", "A.S.D. Civitavecchia 1920";
- 1 câu: năm thuộc ngày mất, đã dùng trong `date('2014-05-12')`.

Sửa: bỏ qua năm đã có trong câu truy vấn gốc, kể cả trong chuỗi hằng. Sau khi sửa:
- gold: 0/10.882 câu bị luật ontology sửa;
- soccer: C3 vẫn cứu 26 câu, không còn câu nào bị hỏng.

**Kiểm định** (số liệu sau khi sửa C3):

| Nguồn | So sánh | Khác biệt EX | CI 95% | Thắng / thua | p (McNemar) |
|---|---|---:|---|---|---:|
| S-exec, dev (1.442) | Sửa so với không sửa | +8,25 | [6,87; 9,71] | 119 / 0 | 3e-36 |
| | Chỉ C1 so với không sửa | +7,07 | [5,83; 8,46] | 102 / 0 | 4e-31 |
| | Thật so với xáo | +0,35 | [0,07; 0,69] | 5 / 0 | 0,06 |
| | Thật so với đảo ngược | +1,18 | [0,62; 1,73] | 17 / 0 | 2e-5 |
| Teacher, tổng (8.529) | Sửa so với không sửa | **+5,59** | [5,11; 6,09] | 478 / 1 | 6e-142 |
| | Thật so với xáo | +1,52 | [1,23; 1,83] | 152 / 22 | 4e-25 |
| | **Thật so với đảo ngược** | **+3,45** | [3,06; 3,83] | 297 / 3 | 4e-84 |
| | C4: thật so với đảo ngược | +0,64 | [0,48; 0,82] | 55 / 0 | 6e-17 |
| | C5: thật so với đảo ngược | +2,80 | [2,46; 3,15] | 242 / 3 | 9e-68 |
| | C3 so với không sửa | +0,30 | [0,20; 0,42] | 26 / 0 | 3e-8 |

Sau khi sửa C3, dữ liệu Teacher (tất cả luật) đạt 73,86, tăng +5,59, chỉ 1 câu bị hỏng. Soccer đạt 75,77.

**Đối chiếu tiêu chí của bước (a):**
1. Biết mỗi ràng buộc góp bao nhiêu: **đạt**. Student nhờ C1. Teacher nhờ C5, C4, C3. C2 không lần nào được áp dụng.
2. Phần tăng là nhờ dữ kiện ontology đúng, có kiểm định: **đạt với dữ liệu Teacher**. Ontology thật hơn đảo ngược +3,45, p < 1e-80; thật hơn xáo +1,52, p < 1e-20. Với Student, phần tăng nằm ở C1 (tầng schema), nên placebo không áp dụng; đã ghi là giới hạn.
3. Không làm hỏng câu đúng: **đạt**. Sau khi sửa C3, còn 1/8.529 câu Teacher bị hỏng (C5, biology) và 0 câu Student.
4. Đo tác dụng C3 trên Student: **không đo được trên dev**. Đồ thị dev terrorist_attack không có quan hệ có khoảng thời gian; chỉ đo được trên test ở cuối. Ghi là giới hạn.

Ghi chú: dữ liệu SFT của lần chạy thử được dựng bằng bộ kiểm trước khi sửa C3. Bản chạy đủ sẽ dựng lại bằng bộ kiểm hiện tại.

### 3.18 Chọn câu bằng ontology trong nhiều ứng viên, thử trên dữ liệu Teacher (01/12/2026)

`src/select_candidates.py`.
- Mỗi câu hỏi train có 5 ứng viên của Teacher (greedy và 4 mẫu).
- Mỗi ứng viên được sửa bằng ontology rồi chạy lại.
- Cách chọn: bỏ phiếu đa số theo kết quả (self-consistency); bản `onto` chỉ xét ứng viên không còn vi phạm ontology.
- Gold chỉ dùng để chấm.

| Đồ thị train | Greedy | Greedy và sửa | Đa số | **Đa số và sửa** | Đa số, sửa và lọc ontology | Trần (ít nhất 1 ứng viên đúng sau sửa) |
|---|---:|---:|---:|---:|---:|---:|
| soccer | 65,75 | 74,95 | 66,96 | **76,26** | 76,31 | 77,84 |
| art | 61,66 | 67,59 | 63,51 | **69,57** | 69,61 | 70,85 |
| biology | 66,78 | 69,49 | 69,27 | **72,33** | 72,20 | 72,86 |
| Tổng 7.087 câu | 64,37 | 70,10 | | **72,19** | 72,17 | 73,30 |

Nhận xét:
- Sửa từng ứng viên rồi mới bỏ phiếu cho độ chính xác 72,19%, gần trần 73,30%, trên toàn bộ câu train, không bỏ câu nào.
- Bộ dữ liệu hiện tại (giữ 5.805 câu có ít nhất 3 phiếu, rồi sửa) bỏ 18% số câu.
- Lọc thêm theo vi phạm ontology sau khi sửa không thêm gì, vì sau khi sửa gần như không còn vi phạm.
- Script này dùng cho bước (b) với Student: sinh greedy và 8 mẫu trên dev, chọn bằng sửa rồi bỏ phiếu.

---

### 3.19 Bước (b): Student sinh nhiều câu, chọn bằng ontology (01/12/2026)

**Mục tiêu và tiêu chí đạt (đặt trước khi chạy):**
1. Có greedy và 8 mẫu cho đủ 1.442 câu dev.
2. Đo EX của các cách chọn với k = 5 và k = 9.
3. So ghép cặp với "greedy và sửa"; có ích nếu tăng có ý nghĩa thống kê (p < 0,05).

**Cấu hình:**
- S-exec (adapter của lần chạy thử) gộp vào mô hình gốc;
- vLLM, greedy và 8 mẫu (nhiệt độ 0,7, top-p 0,95);
- A40, khoảng 15 phút.

Câu greedy lần này đạt 80,31, khác 79,82 của lần trước (cùng mô hình). Lý do là vLLM sinh theo lô không tất định tuyệt đối. Các so sánh dưới đây đều trong cùng lần chạy.

| Cách chọn (không dùng gold) | k = 5 | k = 9 |
|---|---:|---:|
| Greedy | 80,31 | 80,31 |
| Greedy, sửa bằng ontology | 88,28 | 88,28 |
| Đa số, không sửa | 85,51 | 87,10 |
| **Sửa từng ứng viên rồi bỏ phiếu đa số** | **91,82** | **92,65** |
| Sửa, lọc ứng viên còn vi phạm, rồi bỏ phiếu | 91,89 | 92,65 |
| Trần (ít nhất 1 ứng viên đúng sau sửa) | 92,86 | 93,69 |

So ghép cặp với "greedy, sửa":

| Cách chọn | k | Khác biệt | CI 95% | Thắng / thua | p (McNemar) |
|---|---|---:|---|---|---:|
| Đa số, không sửa | 9 | −1,18 | [−2,77; 0,42] | 58 / 75 | 0,17 |
| **Sửa rồi bỏ phiếu** | 5 | **+3,54** | [2,57; 4,51] | 53 / 2 | 9e-14 |
| **Sửa rồi bỏ phiếu** | 9 | **+4,37** | [3,33; 5,41] | 64 / 1 | 4e-18 |

**Đối chiếu tiêu chí:** cả 3 tiêu chí đạt.

Diễn giải:
1. Student 4B, sửa bằng ontology rồi bỏ phiếu trên 9 câu, đạt **92,65 trên dev**. Mức này hơn Teacher 31B (87,45) và hơn cả Teacher có sửa (91,33).
2. **Thứ tự quan trọng.** Bỏ phiếu mà không sửa còn kém greedy có sửa (87,10 so với 88,28). Sửa từng ứng viên bằng ontology rồi mới bỏ phiếu thì vượt cả hai. Nhiều ứng viên của Student sai cùng một lỗi chiều quan hệ; nếu không sửa trước, đa số vẫn sai.
3. Lọc thêm ứng viên còn vi phạm không thêm gì, vì sau khi sửa gần như không còn vi phạm.
4. Chi phí: sinh 9 câu thay vì 1. Với k = 5 đã được +3,54.

Kết quả gốc: `results/cypherbench/student/sample/exec/`.

### 3.20 Chuẩn bị lần thuê 2: chặng dữ liệu (ablation) và chặng train (DPO theo ontology) (01/12/2026)

Ba nhánh train trên cùng bộ kiểm ontology hiện tại (đã sửa C3, có C4 sửa tự động), cùng 5.805 câu hỏi train, cùng prompt:

| Nhánh | Dữ liệu | Tiêu chí đạt (đặt trước khi chạy) |
|---|---|---|
| S-exec-v2 | Câu Teacher chọn theo đa số, **sửa bằng ontology** (1.240 câu được sửa) | Là nhánh chính, thay bản chạy thử; EX dev chưa sửa không thấp hơn bản chạy thử (79,82) quá 1 điểm |
| S-exec-raw | Cùng câu, **không sửa** | So ghép cặp với S-exec-v2 (McNemar, bootstrap); kết quả nào cũng ghi |
| S-DPO | DPO từ S-exec-v2 với 4.000 cặp theo ontology | (1) vi phạm ontology ở câu greedy giảm có ý nghĩa; (2) EX chưa sửa tăng có ý nghĩa; (3) EX sau sửa và bỏ phiếu không thấp hơn S-exec-v2 |

**Cặp DPO** (`src/build_dpo_data.py`, không cần gold).
- Câu tốt: câu đích của S-exec-v2.
- Câu xấu: câu tốt sửa tối thiểu để vi phạm đúng một ràng buộc (*Smaller Models, Better Rejects*; Yang và cộng sự dùng câu đảo chiều). Bộ kiểm phải báo đúng mã ở câu xấu và không báo ở câu tốt.
- Mỗi câu hỏi tối đa 1 cặp, ưu tiên ràng buộc hiếm. Số cặp: 4.000.

| Ràng buộc | Cách tạo câu xấu | Số cặp |
|---|---|---:|
| C1 | Đảo chiều | 2.275 |
| C5 | Bỏ DISTINCT | 1.509 |
| C4 | Bỏ OPTIONAL | 176 |
| C3 | Bỏ "OR end IS NULL" | 40 |

**Train DPO** (`runpod/train_dpo.py`):
- loss DPO (beta 0,1) cộng NLL trên câu tốt (alpha 1, theo RPO/DPOP);
- LoRA mới trên mô hình SFT đã gộp; reference là mô hình SFT;
- lr 1e-5, 1 epoch, 32 cặp mỗi bước.

Đã chạy thử trên máy (mô hình 1,5B, 16 cặp): độ chính xác phần thưởng 0,5 lên 0,875 sau 2 bước.

**Mỗi nhánh sinh greedy và 8 mẫu trên dev**, chấm bằng `src/select_candidates.py`.
- Chạy: `runpod/run2.sh`, khoảng 6 giờ trên A40, khoảng 3,7 USD.
- DPO phụ thuộc S-exec-v2 nên chạy sau; S-exec-raw chạy cuối.

### 3.21 Kết quả lần thuê 2 (01/12/2026)

**S-exec-v2:**
- train 240 bước, 5.832 giây trên A40, loss cuối 0,0135;
- sinh greedy và 8 mẫu trên dev; kết quả gốc ở `results/cypherbench/student/run2/exec2/`.

| Cách chọn (dev, 1.442 câu) | S-exec (chạy thử) | S-exec-v2 |
|---|---:|---:|
| Greedy | 79,82 (lần sinh khác: 80,31) | 79,33 |
| Greedy, sửa bằng ontology | 88,07 / 88,28 | 86,69 |
| Sửa rồi bỏ phiếu, k = 5 | 91,82 | 91,19 |
| **Sửa rồi bỏ phiếu, k = 9** | 92,65 | **92,51** |
| Trần, k = 9 | 93,69 | 94,17 |
| Số câu greedy có vi phạm ontology | 209 | 205 |

So ghép cặp, S-exec-v2, sửa rồi bỏ phiếu (k = 9) so với greedy có sửa: +5,83 [4,58; 7,14], thắng/thua 90/6, p = 2,5e-20.

Tiêu chí của S-exec-v2 (EX greedy không thấp hơn 79,82 quá 1 điểm): **đạt** (79,33). Kết quả cuối (sửa rồi bỏ phiếu) ổn định giữa hai lần train: 92,65 so với 92,51.

**S-DPO** (từ S-exec-v2, 4.000 cặp theo ontology):
- 125 bước; trên dữ liệu train, độ chính xác phần thưởng 1,0, khoảng cách khoảng 6,4, NLL 0,005;
- kết quả gốc ở `results/cypherbench/student/run2/dpo/`.

So ghép cặp với S-exec-v2 trên dev:

| Đo | S-exec-v2 | S-DPO | Khác biệt | CI 95% | Tốt hơn / kém hơn | p |
|---|---:|---:|---:|---|---|---:|
| Câu greedy có vi phạm ontology | 205 | **73** | −132 | | 139 / 7 | 6e-33 |
| Trong đó sai chiều (S_DIRECTION) | 106 | 55 | | | | |
| Trong đó lặp dòng (O_CARDINALITY) | 78 | 14 | | | | |
| EX greedy | 79,33 | **85,09** | +5,76 | [4,09; 7,42] | 118 / 35 | 1e-11 |
| EX greedy, sửa bằng ontology | 86,69 | 88,56 | +1,87 | [0,49; 3,26] | 65 / 38 | 0,01 |
| EX sửa rồi bỏ phiếu, k = 5 | 91,19 | 90,08 | −1,11 | [−2,15; −0,07] | 22 / 38 | 0,05 |
| EX sửa rồi bỏ phiếu, k = 9 | **92,51** | 90,64 | −1,87 | [−2,91; −0,90] | 14 / 41 | 4e-4 |
| Trần (k = 9) | 94,17 | 92,23 | | | | |

Đối chiếu tiêu chí của S-DPO:
1. Vi phạm ontology giảm có ý nghĩa: **đạt** (giảm 64%, p = 6e-33).
2. EX chưa sửa tăng có ý nghĩa: **đạt** (+5,76, p = 1e-11).
3. EX sau sửa và bỏ phiếu không thấp hơn S-exec-v2: **không đạt** (−1,87 với k = 9, p = 4e-4).

**Diễn giải:**
- DPO theo ontology dạy Student tự tránh vi phạm: lỗi chiều giảm một nửa, lỗi lặp dòng giảm 82%. Câu greedy tăng gần 6 điểm, không cần bộ sửa.
- Nhưng DPO làm các mẫu ít đa dạng hơn: trần k = 9 giảm từ 94,17 xuống 92,23. Vì vậy bỏ phiếu được lợi ít hơn.
- Kết quả là một **đánh đổi chi phí và độ chính xác**:
  - S-DPO một lần sinh, có sửa: 88,56;
  - S-exec-v2 cần 9 lần sinh để đạt 92,51.
- Chưa thử tăng nhiệt độ lấy mẫu cho S-DPO để lấy lại độ đa dạng.

**S-exec-raw (dữ liệu không sửa) và lấy mẫu nhiệt độ 1,0** (dev, 1.442 câu; kết quả gốc ở `results/cypherbench/student/run2/`):

| Nhánh | Câu greedy có vi phạm | EX greedy | EX greedy, sửa | EX sửa rồi bỏ phiếu, k = 9 | Trần, k = 9 |
|---|---:|---:|---:|---:|---:|
| S-exec-raw (dữ liệu không sửa) | 304 | 77,32 | 87,52 | 92,86 | 95,15 |
| S-exec-v2 (dữ liệu sửa bằng ontology), nhiệt độ 0,7 | 205 | 79,33 | 86,69 | 92,51 | 94,17 |
| S-exec-v2, nhiệt độ 1,0 | 206 | 79,47 | 86,82 | **93,07** | 95,15 |
| S-DPO, nhiệt độ 0,7 | **73** | **85,09** | **88,56** | 90,64 | 92,23 |
| S-DPO, nhiệt độ 1,0 | 73 | 85,09 | 88,56 | 91,12 | 93,13 |

So ghép cặp (McNemar, bootstrap 95%):

| So sánh | Khác biệt | CI 95% | Thắng / thua | p |
|---|---:|---|---|---:|
| S-exec-v2 − S-exec-raw, EX greedy | +2,01 | [0,35; 3,61] | 86 / 57 | 0,019 |
| S-exec-v2 − S-exec-raw, EX greedy có sửa | −0,83 | [−2,15; 0,49] | 42 / 54 | 0,26 |
| S-exec-v2 − S-exec-raw, sửa rồi bỏ phiếu | −0,35 | [−1,25; 0,49] | 18 / 23 | 0,53 |
| S-DPO (1,0) − S-exec-v2 (0,7), sửa rồi bỏ phiếu | −1,39 | [−2,36; −0,42] | 16 / 36 | 0,008 |
| S-DPO (1,0) − S-exec-v2 (1,0), sửa rồi bỏ phiếu | −1,94 | [−2,84; −1,04] | 10 / 38 | 6e-5 |
| S-DPO (1,0) − S-DPO (0,7), sửa rồi bỏ phiếu | +0,49 | [0,14; 0,90] | 7 / 0 | 0,016 |
| S-exec-v2 (1,0) − S-exec-v2 (0,7), sửa rồi bỏ phiếu | +0,55 | [0,00; 1,11] | 12 / 4 | 0,08 |

**Đối chiếu tiêu chí:**
- S-exec-raw (có so ghép cặp và p-value): **đạt**.
- S-DPO, tiêu chí 3: **vẫn không đạt** khi tăng nhiệt độ lên 1,0 (−1,39 so với S-exec-v2, p = 0,008).

**Diễn giải:**
1. **Ontology khi train làm Student tự tuân thủ ontology hơn**, có ý nghĩa thống kê:

   | Nhánh | Câu greedy vi phạm | EX greedy |
   |---|---:|---:|
   | Dữ liệu không sửa | 304 | 77,32 |
   | Dữ liệu sửa bằng ontology | 205 | 79,33 |
   | Thêm DPO theo ontology | 73 | 85,09 |

2. **Khi đã sửa bằng ontology lúc chạy, phần lợi từ chặng dữ liệu không còn khác biệt có ý nghĩa** (−0,35, p = 0,53). Hai chặng chồng lấn: bộ sửa lúc chạy gỡ chính các lỗi mà dữ liệu sạch giúp tránh. Phải viết đúng như vậy, không cộng dồn tác dụng.
3. **DPO tốt nhất khi chỉ sinh một câu** (88,56 có sửa). Nhưng nó giảm độ đa dạng, nên kém khi sinh nhiều câu rồi bỏ phiếu. Tăng nhiệt độ lấy lại được một phần (+0,49) nhưng chưa đủ.
4. **Cấu hình tốt nhất trên dev:** S-exec-v2, nhiệt độ 1,0, sửa từng câu bằng ontology rồi bỏ phiếu trên 9 câu: **93,07**. Teacher 31B: 87,45; Teacher có sửa: 91,33.

## 4. Nhật ký quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 18/11/2026 | Chuyển từ MedT2C sang **CypherBench** | Có test trên đồ thị chưa thấy, có QID Wikidata, có SOTA mạnh để so sánh |
| 18/11/2026 | Baseline SOTA = **Cypher-RI** (69,59) | Cùng base model 7B; mới nhất (NeurIPS 2025) |
| 18/11/2026 | Dùng **đồ thị đầy đủ** (không dùng bản sampled) khi chấm | Đúng thiết lập của bài báo |
| 18/11/2026 | Mốc zero-shot chính = **21,59** (tự đo), 13,12 chỉ để tham khảo | 13,12 không tái lập được theo giao thức CypherBench; mốc tự đo khắt khe hơn |
| 18/11/2026 | `graph_info.json` = tri thức có sẵn, **không** tính là đóng góp | Tránh bị phản biện "ontology chỉ là chép lại chú thích tay của tác giả" |
| 18/11/2026 | **Ưu tiên chứng minh ontology (mục 2) trước distillation** | Đóng góp chính của đề tài là ontology; thí nghiệm suy luận rẻ, cho bằng chứng sớm trên nhiều model |
| 19/11/2026 | Ontology báo **bản số/tính bắt buộc theo dữ liệu thật**, không chỉnh theo chú thích tay | Truy vấn đúng phụ thuộc dữ liệu thật (vd. có cần OPTIONAL MATCH không) |
| 19/11/2026 | So nhánh bằng **bootstrap ghép cặp + McNemar** trên cùng câu hỏi | Hai nhánh chạy trên cùng 2.348 câu; ghép cặp nhạy hơn so hai CI riêng |
| 19/11/2026 | Builder chỉ dùng Neo4j + Wikidata (qua QID), **không dùng câu hỏi benchmark hay graph_info**; ngưỡng chỉnh trên đồ thị train | Đảm bảo tổng quát cho KG bất kỳ (RQ3) và tránh rò rỉ từ test |
| 20/11/2026 | Chạy sinh trên **Kaggle 2x T4** (dataset prompt dựng sẵn) | Máy cá nhân 5 giờ/nhánh và ngủ giữa chừng; chấm vẫn làm trên máy vì cần Neo4j |
| 20/11/2026 | **Chỉ so trong cùng backend** (MLX bf16 riêng, Kaggle fp16 riêng) | Hai backend cho dự đoán khác nhau ở 82% câu |
| 20/11/2026 | Đối thủ trực tiếp mới: **CypherGuard** (88,5 trên CypherBench, model API). Định vị lại: model mở nhỏ + tri thức ontology ngoài schema + đối chứng chặt | Pipeline nhiều tầng nói chung đã có người làm trên cùng benchmark |
| 20/11/2026 | **Thẻ ontology trong prompt không phải đóng góp chính**; chuyển sang dùng ontology chủ động (kiểm/sửa, chọn ứng viên, huấn luyện) | C = placebo trên cả hai backend |
| 20/11/2026 | Tinh chỉnh chỉ trên **dev (đồ thị train)**, chốt verifier v1 rồi chạy test **một lần** | Tránh rò rỉ từ test; kết quả test (+3,83) khớp dev1 ngẫu nhiên (+4,0) |
| 21/11/2026 | Luật chỉ được gửi cho Teacher sửa khi **đã kích hoạt trên dev ≥ 20 câu và 0 câu thua**; kết quả test `repair-v1` giữ nguyên 34,03 | O_SEMANTIC_DIR chưa từng kích hoạt trên dev, đến test làm hỏng 42 câu |
| 24/11/2026 | Theo góp ý của thầy: **không cải thiện Teacher**, chọn Teacher có sẵn ≥ 60%: **Gemma 4 31B zero-shot (77,6% EX trên test CypherBench, theo CYGNET)**. Student: **Qwen3.5-4B** (zero-shot 30,39%) thay cho 1,5B | Thầy yêu cầu Teacher sẵn có, mạnh; khoảng cách 31B xuống 1,5B quá xa (Small Models Struggle to Learn from Strong Reasoners, ACL Findings 2025) |
| 25/11/2026 | Pipeline chưng cất theo **Arctic-Text2SQL-R1** (SFT rồi GRPO). Baseline: reward thực thi + cú pháp (Arctic) và thêm reward schema linking (Reasoning-SQL). Phương pháp: thêm **reward vi phạm ontology** (4 luật: chiều/kiểu, tồn tại, khoảng thời gian, quan hệ không bắt buộc) và làm sạch dữ liệu SFT bằng ontology. Bỏ luật chiều đọc theo nghĩa | Công thức SFT + GRPO đang dẫn đầu cho mô hình nhỏ text-to-SQL; chưa có bài dùng vi phạm ontology làm reward; bộ kiểm ontology hay báo nhầm (What Does an Ontology Catch?, 2026) nên chỉ giữ luật không làm hỏng câu đúng |
| 27/11/2026 | Chốt Giai đoạn 2 (mục 3), thay một phần quyết định ngày 24–25/11: Student đổi sang **Qwen3-4B-Instruct-2507**; pipeline chính là **SFT + DPO**, GRPO chuyển thành phần mở rộng; ontology gồm **4 ràng buộc** (C1 chiều/kiểu, C2 tồn tại, C3 khoảng thời gian, C4 quan hệ không bắt buộc), bỏ O_SEMANTIC_DIR và O_TIME_MISSING; dev là đồ thị terrorist_attack | Qwen3.5 dùng kiến trúc lai Gated DeltaNet, cần transformers ≥ 5.2 và kernel riêng, rủi ro trên T4/MLX. Kế hoạch GR2 ghi "hàm Loss hoặc DPO"; DPO chạy offline, việc chạy Cypher làm trên máy, không cần Neo4j trên GPU thuê. Kiểm trên gold: O_SEMANTIC_DIR báo nhầm 519/2.348 câu gold test, O_TIME_MISSING 29 câu; 6 luật còn lại báo nhầm 0/8.590 câu gold |
| 27/11/2026 | Ontology **không xây từ đầu**: tái sử dụng schema CypherBench và `graph_info.json`, sửa và bổ sung bằng dữ liệu thật; biểu diễn bằng OWL 2 (từ vựng) + SHACL (ràng buộc); xây theo Ontology Development 101. Thêm yếu tố **nguồn ontology** vào thí nghiệm | Ràng buộc C4 từ dữ liệu bắt 48 lỗi (chính xác 93,4%), từ chú thích tay bắt 27 lỗi (97,1%) và là tập con; hai nguồn lệch nhau ở 42% chiều quan hệ; Wikidata không có ràng buộc "bắt buộc" |
| 27/11/2026 | Chạy Teacher Gemma 4 31B trên RunPod (1 × H100, khoảng 4 USD): test EX **69,21** (CI 67,46–71,08), dev 87,45; sinh đủ dữ liệu train (7.087 greedy + 28.348 mẫu) | Đạt mức thầy yêu cầu nhưng thấp hơn mốc CYGNET 77,6 khoảng 8,4 điểm; ghi số tự đo, còn phải đối chiếu cấu hình CYGNET và phân tích câu sai (mục 3.2) |
| 21/11/2026 | Giai đoạn 2 đặt là **chưng cất không cần nhãn**: ontology thay gold làm bộ lọc, gold chỉ là cận trên | Train có gold nên lọc bằng gold mạnh nhất; nếu không đặt bài toán như vậy, ontology không có vai trò riêng trong chưng cất |

## 5. Tái lập kết quả

```bash
# Sinh + nạp đồ thị + chấm 7 đồ thị (zero-shot Teacher)
nohup scripts/cb_run_zero_shot_all7.sh > results/cypherbench/zero_shot_all7_pipeline.log 2>&1 &
# Đối chiếu giao thức (cb_chat | cb_raw | cypherri), 30 câu/đồ thị
.venv-cb/bin/python src/cb_run_protocol.py --model Qwen/Qwen2.5-Coder-7B --protocol cypherri --per_graph 30 \
    --out results/cypherbench/protocol_probe/base_cypherri
scripts/cb_eval_sequential.sh results/cypherbench/protocol_probe/base_cypherri
# Phân loại lỗi
.venv-cb/bin/python src/cb_error_analysis.py --pred_dir results/cypherbench/zero_shot/qwen2.5-coder-7b-instruct
# Nhánh C (thẻ ontology tự xây) + chấm + so ghép cặp với nhánh A
.venv-cb/bin/python src/cb_run_protocol.py --model Qwen/Qwen2.5-Coder-7B-Instruct --protocol cb_chat_card --card auto \
    --out results/cypherbench/rq1/qwen7b_instruct_C_auto
scripts/cb_eval_sequential.sh results/cypherbench/rq1/qwen7b_instruct_C_auto
cd src && ../.venv-cb/bin/python cb_compare.py --a ../results/cypherbench/zero_shot/qwen2.5-coder-7b-instruct \
    --b ../results/cypherbench/rq1/qwen7b_instruct_C_auto --out ../results/cypherbench/rq1/compare_A_vs_C.json; cd ..
# Sinh 4 nhánh trên Kaggle (2x T4) rồi chấm trên máy
cd src && ../.venv-cb/bin/python kaggle_build_prompts.py && cd ..
scripts/kaggle_rq1.sh push "Qwen/Qwen2.5-Coder-7B-Instruct" "A B C D"; scripts/kaggle_rq1.sh status; scripts/kaggle_rq1.sh pull
K=results/cypherbench/rq1_kaggle/qwen2.5-coder-7b-instruct; scripts/cb_eval_multi.sh $K/A $K/B $K/C $K/D
# Ontology Builder cho 10 đồ thị + đối chiếu với graph_info.json
scripts/build_ontologies.sh
# Xem thẻ ontology của một đồ thị (auto | graphinfo | placebo)
cd src && ../.venv-cb/bin/python -m ontology.card politics auto
```
