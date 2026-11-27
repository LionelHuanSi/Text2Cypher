# Tài liệu tham khảo đã đọc

Cập nhật: 23/11/2026. Ghi lại các bài đã đọc và đánh giá theo tiêu chí chọn Teacher của đề tài.

**Tiêu chí chọn Teacher** (theo yêu cầu của thầy):
1. Là một phương pháp Text-to-Cypher có train, không phải zero-shot.
2. Đạt từ 60% EX trở lên.
3. Train và chạy được bằng tài nguyên cá nhân (máy 32 GB, Kaggle 2×T4, hoặc 1 GPU).

---

## 1. Ứng viên Teacher

### Yang và cộng sự 2026: pipeline SFT + DPOP trên Hetionet (ứng viên tốt nhất)

- **Tên:** Enhancing knowledge graph interactions: A comprehensive Text-to-Cypher pipeline with large language models
- **Nơi đăng:** Information Processing and Management 63 (2026) 104280. DOI: 10.1016/j.ipm.2025.104280
- **Tác giả liên hệ:** Chao Yang (chao.1.yang@aalto.fi), Jinzhi Lu (jinzhl@buaa.edu.cn)
- **Đồ thị:** Hetionet (y sinh), 47.031 nút, 2,25 triệu cạnh, 11 loại nút, 24 loại quan hệ. Công khai: github.com/hetio/hetionet
- **Phương pháp:**
  - Sinh dữ liệu từ template: 78 template chung, dùng cho SFT; 43 template theo từng quan hệ, mỗi template có một câu đúng chiều và một câu sai chiều, dùng cho DPO.
  - GPT-4o viết lại câu hỏi, chọn lọc bằng MMR. Được 4.856 cặp cho SFT và 1.290 cặp cho DPOP.
  - Train: SFT bằng LoRA (rank 8, 3 epoch), sau đó DPOP (một biến thể của DPO).
  - Lúc chạy: tìm thực thể, rút phần schema liên quan, sửa cách viết tên thực thể.
- **Kết quả (EX trên bộ test 240 câu viết tay):**

| Mô hình | EX |
|---|---:|
| GPT-4o (prompt tốt nhất) | 72,1 |
| CodeLlama-13B sau train | 69,2 |
| CodeLlama-7B sau train | 66,7 |
| Llama-3.1-8B sau train | 63,3 (trước train: 33,8) |

- **Phần DPOP:** cộng khoảng 6 điểm, giảm lỗi chiều quan hệ (11 xuống 6 câu ở mức trung bình).
- **Đánh giá:** đạt 3 trên 4 tiêu chí. Không có code; dữ liệu và bộ test "available on request".
- **Hạn chế:** một đồ thị duy nhất, train và test trên cùng đồ thị; bộ test chỉ 240 câu.
- **Liên hệ đề tài:** đây là DPO với cặp đúng / vi phạm ràng buộc **chiều quan hệ** (mức schema). Đề tài mở rộng lên **ràng buộc ontology** (khoảng thời gian, quan hệ không bắt buộc, nghĩa quan hệ) và áp dụng vào chưng cất.
- **Trạng thái:** đã gửi email xin mô hình, bộ test, dữ liệu train và code (23/11/2026).

### Tran và cộng sự 2025: SFT + GRPO trên Qwen2.5-3B

- **Tên:** Refining Text2Cypher on Small Language Model with Reinforcement Learning Leveraging Semantic Information
- **Nơi đăng:** Applied Sciences (MDPI) 15(15), 8206, 2025
- **Phương pháp:** SFT, sau đó GRPO với nhiệm vụ phụ (trích key-value, trích bộ ba quan hệ). Reward so chuỗi với gold.
- **Kết quả:** 85,04% EX trên bộ tự gom (11 schema train, 3 schema test là phim và Northwind); chỉ SFT 80,01%. Trên một phần Neo4j Text2Cypher (1.460 câu): 56,23%.
- **Tài nguyên:** 1 RTX 4090 24 GB, khoảng 5 giờ.
- **Đánh giá:** đạt trên 60% và vừa tài nguyên, nhưng **không có code, bộ dữ liệu chính không công bố**. Bộ test dễ (schema nhỏ).

---

## 2. Bài nền (benchmark và SOTA đang dùng)

### CypherBench (Feng, Papicchio, Rahman; ACL 2025)

- arXiv 2412.18702. Dữ liệu: HuggingFace megagonlabs/cypherbench. Code: github.com/megagonlabs/cypherbench
- 11 đồ thị từ Wikidata, 7,8 triệu thực thể. Train 4 đồ thị (8.534 câu), test 7 đồ thị chưa thấy (2.348 câu).
- Thước đo: EX, PSJS, Exec. Zero-shot: GPT-4o 60,18; Claude-3.5-Sonnet 61,58; mô hình dưới 10B đều dưới 20%.
- Có `graph_info.json` chú thích tay bản số, tính bắt buộc, quan hệ kéo theo. Đề tài dùng file này làm đáp án để chấm Ontology Builder, không dùng làm ontology.
- Chi tiết: Google Doc "Tìm hiểu bài báo CypherBench (ACL 2025)".

### Cypher-RI (Su và cộng sự; NeurIPS 2025)

- Học tăng cường GRPO trên Qwen2.5-Coder-7B (bản base); mô hình tự chọn phần schema trước khi sinh Cypher.
- 69,59% EX trên test CypherBench (GPT-4o 60,18). SFT: 44,34 trên test nhưng 85,66 trên train (học thuộc).
- 4 GPU A800, không công bố code và mô hình.
- Chi tiết: Google Doc "Tìm hiểu bài báo Cypher-RI (NeurIPS 2025)".

---

## 3. Bộ dữ liệu đáng chú ý

### bio2C (Cavalleri, Bou Kanaan, Mesiti; preprint ResearchSquare 2026)

- **Tên:** A Biomedical Benchmark and Modular RAG Framework for Text2Cypher. DOI: 10.21203/rs.3.rs-10463153/v1
- 2.500 cặp câu hỏi và Cypher **viết tay**, trên RNA-KG (99 nghìn nút, 1,6 triệu cạnh, 27 loại nút, 138 loại quan hệ). 5 mức: một nút, 1, 2, 3 bước, nâng cao.
- **Mở hoàn toàn:** github.com/BioDataUniMI/bio2C, Zenodo 10.5281/zenodo.21486966. Neo4j công khai tại neo4j.biodata.di.unimi.it (tài khoản và mật khẩu: Text2Cypher).
- RNA-KG được **xây trên ontology** (Cavalleri và cộng sự, Scientific Data 2024).
- Kết quả: GPT-4o fine-tune + RAG đạt Pass 89,3; Llama-3.1-8B sau fine-tune chỉ 40,3. Thước đo Coverage dễ hơn EX.
- **Đánh giá:** không dùng làm Teacher, nhưng **rất hợp làm benchmark thứ hai** nếu đề tài theo hướng y sinh.

---

### Text2Cypher-Hub: bio2C, twt2C, fin2C (Cavalleri, Bou Kanaan, Mesiti; preprint ResearchSquare 09/2026)

- **Tên:** A Community-driven Hub for High-Quality Text2Cypher Benchmarks and Resources. DOI: 10.21203/rs.3.rs-10655389/v1
- Mở rộng bài bio2C: 3 bộ viết tay, tổng 6.500 cặp, 5 mức độ khó:
  - **bio2C**: y sinh, miRNA-KG, đồ thị xây trên ontology (zenodo.21486966);
  - **twt2C**: mạng xã hội, Russian Twitter Trolls, không có ontology (zenodo.21682439);
  - **fin2C**: tài chính (zenodo.21839034).
- Có thử tổng quát hóa sang đồ thị khác: MedT2C (500 cặp).
- Code: github.com/BioDataUniMI/text2cypher-composer. Trang hub: t2chub.biodata.di.unimi.it
- Kết quả trên bio2C (Coverage): Llama-3.1-8B fine-tune 40,3; GPT-4o fine-tune + RAG 89,3.
- **Đánh giá:** không dùng làm Teacher. Hợp làm benchmark thứ hai. Có cặp đồ thị **có ontology (bio2C) và không có ontology (twt2C)**, có thể dùng để thử xem ràng buộc ontology giúp nhiều hơn ở đồ thị có ontology không.

---

## 4. Công trình liên quan cần trích dẫn

| Bài | Nội dung chính | Ghi chú |
|---|---|---|
| **DistilCypherGPT** (You Li Chong, Chin Poo Lee, Kian Ming Lim; Data Mining and Knowledge Discovery 39(6), 2025; DOI 10.1007/s10618-025-01157-9). **Đã đọc bản đầy đủ** (references/papers/Distilation-paper.pdf) | Chưng cất cổ điển kiểu Hinton: Teacher GPT-2 12 lớp (124M, đã fine-tune) → Student GPT-2 8 lớp (96M). Loss = 0,7·CE với gold + 0,3·KL trên logit (nhiệt độ τ = 4). Train trên Kaggle P100 | Đồ thị thông tin tuyển sinh Multimedia University: 852 nút, 1.095 cạnh. 2.240 câu hỏi theo 15 loại, tăng cường lên 11.200 câu; chia 80/20 ngẫu nhiên nên **câu test gần như là biến thể của câu train**. Cypher gần như cùng một mẫu `MATCH (a)<-[r]-(c) WHERE c.name = ... RETURN a.prop`. Kết quả: Teacher 99,82%, Student 99,51%; nhỏ hơn 23%, nhanh hơn 30%. "Accuracy" là tỷ lệ câu không lỗi/khớp, không phải EX trên đồ thị chưa thấy. Không có ràng buộc ontology, không có schema chưa thấy. Cần xác suất từng token của Teacher (khác ràng buộc chưng cất ở mức câu của đề tài) |
| Schema Selection-Based SFT (Yu và cộng sự; IEEE AICSIP 2026) | GPT-4o làm Teacher sinh lời giải có bước chọn schema, lọc bằng gold, SFT cho Qwen 7B | 44,34 EX trên CypherBench; số liệu trùng khớp với dòng SFT của Cypher-RI. Gần ý tưởng đề tài nhưng lọc bằng gold |
| CYQUARK (Cazzaro và cộng sự; arXiv 2606.14325) | Sinh dữ liệu từ đồ thị rồi fine-tune Qwen3.5 0,8B và 4B | 84–85% trên CypherBench, nhiều khả năng sinh dữ liệu trên chính đồ thị test. Code sinh dữ liệu công khai |
| CypherSmith (Zhang và cộng sự; ACL 2026, Amazon) | 518 nghìn mẫu tổng hợp, lọc theo likelihood | 74,8 trên CypherBench; 8 GPU H100 |
| CypherGuard (Chen và cộng sự; arXiv 2610.41755) | Sửa lỗi lúc chạy dựa trên cơ sở dữ liệu | 88,5 trên CypherBench với mô hình API |
| CypherCoT (Ma và cộng sự; IEEE TCSS 2026) | LoRA + CoT cố định + sửa bằng thực thi | Chỉ báo BLEU và EM, không có EX. Code: github.com/ShermonMa/T2CoT |
| Domain-Agnostic Text2Cypher (Saleh, Tur, Saygin; preprint 2026) | Sinh 835 cặp bằng GPT, LoRA Llama-8B; có bộ sửa và bộ kiểm Cypher theo schema | Dưới 60%. Code: github.com/ahmmadsaleh86/Multi-Domain-Text2Cypher |
| Text2Cypher (Ozsoy và cộng sự; GenAIK, COLING 2025) | Bộ dữ liệu Neo4j 44.387 câu | Chấm chủ yếu theo chuỗi |
| Lehmacher, Kamasoglu, Paetzold-Byhain (IEEE Access 14, 2026; BMW) | So sánh 3 cách trên đồ thị thiết kế xe của BMW: GPT-4 + embedding + few-shot (96,88%); Codestral-22B fine-tune QLoRA 4-bit trên 5.000 cặp (90,31%); mô hình Neo4j gemma-2-9B (55,00%). Test 320 câu | Đồ thị rất nhỏ (143 nút, 506 cạnh), train và test cùng đồ thị nên dễ. Fine-tune trên 1 A100 40 GB, 1 epoch. Dữ liệu (đã lược bớt) để trên GitHub của tác giả. **Đáng trích dẫn:** phân tích lỗi cho thấy lỗi chính là chọn sai loại quan hệ, sai chiều quan hệ, thiếu bước đi, không phải lỗi cú pháp; tác giả nêu "độ phức tạp ontology" là hướng mở |
| **CYGNET** (Tomczak; arXiv 2606.04645, 06/2026) | Cổng kiểm tra trước khi chạy: kiểm cú pháp, schema, chạy thử trên đồ thị giả dựng từ schema; câu lỗi được LLM sửa lặp lại | Trên test CypherBench (2.348 câu), **zero-shot**: Gemini 3.1 Pro 85,3; Gemini 3 Flash 83,8; **Gemma 4 31B 77,6; Gemma 4 26B 64,3** (mô hình mở); Gemini 2.5 Flash Lite 43,8. Bộ kiểm chỉ thêm 0 đến 1,35 điểm, vì lỗi còn lại chủ yếu là **lỗi ngữ nghĩa**, kiểm cấu trúc không bắt được. Tác giả nêu rõ: đổi tên thuộc tính hợp lệ là giới hạn mà kiểm cấu trúc không vượt qua, phải cần kiểm ngữ nghĩa. Code: github.com/softmatsg/thulge-cygnet-rel |
| ID-RAG (Yu, Pelletreau-Duris; VU Amsterdam) | Mô hình nhỏ chỉ nhận dạng ý định và thực thể, rồi ánh xạ vào template Cypher viết sẵn; thử trên 2WikiMultihopQA với Qwen3.5-9B | Không sinh Cypher tự do, không liên quan trực tiếp. Code: github.com/UNeverKnowBest/RAG_comparison |
| TransKGQA (Chong, Lee và cộng sự; IEEE Access 12, 2024) | Không sinh Cypher: so câu hỏi với 10.004 câu mẫu bằng Sentence Transformer rồi lấy một trong 715 Cypher viết sẵn. F1 78% | Đồ thị thông tin tuyển sinh Multimedia University (852 nút). Cùng nhóm tác giả với DistilCypherGPT, nên nhiều khả năng con số 99,51% của DistilCypherGPT đo trên đồ thị nhỏ và dễ này |

---

## 5. Bảng tổng hợp kết quả trên test CypherBench (tìm ngày 23/11/2026)

Các con số đến từ nhiều bài, cách chấm có thể khác nhau. Riêng bài CYQUARK lấy **trung bình theo 7 đồ thị**, các bài khác lấy trung bình theo câu hỏi.

**Mô hình mở, đạt từ 60% trở lên:**

| Mô hình | Cỡ | Cách chạy | EX | Nguồn |
|---|---|---|---:|---|
| cheon-cypher-0.8b-v1 | 0,8B | Fine-tune (không công bố cách train) | 88,91 | Trang mô hình HuggingFace; giấy phép CC-BY-NC-4.0 |
| CYQUARK-4B / 0,8B | 4B / 0,8B | Fine-tune trên dữ liệu sinh từ đồ thị | 85,38 / 84,09 | CYQUARK; không công bố mô hình |
| **Gemma 4 31B** | 31B | Zero-shot | **77,6** | CYGNET |
| CypherSmith | dưới 10B | Fine-tune 518 nghìn mẫu | 74,8 | CypherSmith; không công bố |
| Cypher-RI | 7B | Học tăng cường | 69,59 | Cypher-RI; không công bố |
| **Qwen3.6-27B** | 27B | Zero-shot | **64,54** | CYQUARK (trung bình theo đồ thị) |
| **Gemma 4 26B** | 26B | Zero-shot | **64,3** | CYGNET |

**Mô hình đóng (API):** GPT-5.5 88,79; Claude Opus 4.7 88,58; Gemini 3.1 Pro 85,3; Gemini 3 Flash 83,8; Claude Sonnet 4.6 71,76; GPT-5 64,8; GPT-5.4-mini 63,42; Claude-3.5-Sonnet 61,58; GPT-4o 60,18.

**Mô hình mở dưới 60%:** Qwen2.5-Coder-7B SFT 44,34; Qwen2.5-Coder-14B 43,1; Qwen2.5-72B 41,87; Llama-3.1-70B 38,84; Qwen3.5-9B 36,83; Qwen3.5-4B 30,39; Llama-3.1-8B 18,82; Qwen2.5-Coder-7B 13,12 đến 21,59.

**Nhận xét:**
- Mô hình mở mới (Gemma 4, Qwen3.6) chạy zero-shot đã vượt 60%.
- Mô hình nhỏ dưới 1B, sau khi fine-tune trên dữ liệu sinh từ đồ thị, đã đạt 84–89%. Nhiều khả năng dữ liệu được sinh trên chính các đồ thị test. Vì vậy "chưng cất xuống mô hình nhỏ trên CypherBench" không còn là điểm mới; điểm mới phải nằm ở **ràng buộc ontology** và thiết lập **đồ thị chưa thấy**.

Bài khác đã xem:
- **STRuCT-LLM** (Novo Nordisk, ICLR 2026; github.com/bouv/STRuCT-LLM): SQL + Cypher với GRPO; không test trên CypherBench; dùng 32 GPU H100.
- **CypherTurn** (EMNLP 2026): benchmark hội thoại nhiều lượt. Ghi nhận Cypher-RI tái chạy chỉ được 1,3%, vì đầu ra lẫn phần suy luận.
- **Mind the Query** (EMNLP 2025 Industry): benchmark; DeepSeek-V3 zero-shot 76,75.

---

## 6. Chưng cất cho sinh truy vấn (tìm ngày 23/11/2026)

**Teacher đã chốt:** Gemma 4 31B, zero-shot, 77,6% EX trên test CypherBench (theo CYGNET).

| Nhóm phương pháp | Bài tiêu biểu | Ý chính | Dùng được không (chỉ chưng cất ở mức câu) |
|---|---|---|---|
| Chưng cất dữ liệu, lọc bằng thực thi | Distill-C (arXiv 2504.00048); EvolSQL (arXiv 2601.04875, 7B đạt 65,1% BIRD dev với 1/18 dữ liệu SynSQL); ExeSQL (EMNLP Findings 2025) | Teacher sinh dữ liệu; lọc bằng chạy thử, so khớp mẫu, LLM chấm. Student có thể bằng hoặc vượt Teacher | Có. Đây là baseline chính |
| Chưng cất chuỗi suy luận có cấu trúc | Struct-SQL (arXiv 2512.17053) | Suy luận theo dạng kế hoạch truy vấn, hơn suy luận tự do 8,1% | Có |
| Chưng cất ưu tiên (DPO) | ExCoT (arXiv 2503.19988); ExeSQL; **Smaller Models, Better Rejects** (arXiv 2609.38987) | Câu tốt lấy từ Teacher. Câu xấu lấy từ **mô hình nhỏ hơn** thì tốt hơn câu xấu do chính Student sinh; câu xấu có xác suất thấp truyền tri thức tốt hơn | Có |
| Giảm lệch giữa lúc train và lúc chạy | KID (EMNLP Findings 2024, arXiv 2410.11371) | Train trên dữ liệu "không hoàn hảo" mô phỏng lỗi tích lũy khi sinh; tăng tới 5,83% | Có |
| Học tăng cường với reward dày | FINER-SQL (arXiv 2605.03465; 3B đạt 67,73% BIRD; code github.com/thanhdath/finer-sql) | GRPO, cho điểm từng phần khi SQL đúng một phần, thay cho reward 0/1 | Có, làm bước cuối |
| Chưng cất on-policy | SERL-SQL (arXiv 2608.00485; 14B đạt 76,56% BIRD); Prep-OPD (arXiv 2610.04950) | Teacher chấm từng token trên câu Student sinh ra | **Không**: cần xác suất từng token của Teacher, trái với ràng buộc chưng cất ở mức câu |
| Text-to-Cypher | Yang và cộng sự 2026 (DPOP, câu xấu là câu sai chiều); DistilCypherGPT; Schema Selection SFT | Chỉ dùng ràng buộc mức schema, hoặc lọc bằng gold | Là các baseline trực tiếp |
| Text-to-SPARQL | GRPO trên DBLP (arXiv 2605.20066) | Không tìm thấy bài chưng cất | Khoảng trống |

**Số liệu đã đọc kỹ (25/11/2026):**

| Phương pháp | Teacher → Student | Cách làm | Kết quả |
|---|---|---|---|
| **OmniSQL** (arXiv 2503.02240; github.com/RUCKBReasoning/OmniSQL) | Nhiều LLM mở (Qwen2.5 7–72B, Qwen2.5-Coder, Llama 3.1, DeepSeek Coder) → Qwen2.5-Coder 7B/14B/32B | Sinh 2,5 triệu mẫu (cơ sở dữ liệu, SQL, câu hỏi, CoT) trên 16 nghìn cơ sở dữ liệu tổng hợp; chỉ SFT | BIRD dev 63,9 (7B, greedy), 66,1 (bỏ phiếu 8 lần); Spider test 87,9. GPT-4o 61,9; DeepSeek-V3 63,2. Mở toàn bộ code, dữ liệu, mô hình |
| **Arctic-Text2SQL-R1** (arXiv 2505.20315) | Khởi tạo từ OmniSQL | GRPO, reward = thực thi + cú pháp | 7B: BIRD dev 68,9, test 68,5; 32B: 70,5 / 71,8 |
| **Struct-SQL** (arXiv 2512.17053) | GPT-4o → Qwen3-4B | CoT theo kế hoạch thực thi (giống EXPLAIN); chỉ giữ câu chạy đúng; 1.000 mẫu; QLoRA | BIRD mini-dev: 45,0 (CoT tự do 36,9; SFT gold 34,3; Student chưa train 17,0; Teacher 53,6). BIRD test 60,42 |
| **SENSE** (ACL 2024, arXiv 2408.03256) | GPT-4 (dữ liệu mạnh) + DeepSeek-Coder-1.3B (dữ liệu yếu) → CodeLlama 7B/13B | SFT trên dữ liệu mạnh; mô hình yếu sinh SQL, chạy so với gold để tạo cặp DPO | 13B: BIRD dev 55,5, test 63,4. Bỏ phần DPO giảm 1,9–2,6 điểm BIRD |
| SERL-SQL (arXiv 2608.00485) | Chưa nêu tên | Chưng cất on-policy: Teacher chấm lại từng token | 14B: BIRD dev 76,56; Spider test 89,92. Cần xác suất từng token của Teacher |

**Đọc bản đầy đủ (27/11/2026):**
- **FINER-SQL** (arXiv 2605.03465; github.com/thanhdath/finer-sql): bước 1, chưng cất chuỗi suy luận từ nhiều Teacher (DeepSeek-R1, GPT-oss-120B, Qwen2.5-72B, GPT-4o) rồi SFT; bước 2, GRPO với 4 reward: định dạng, thực thi, memory (giống các chuỗi suy luận đã kiểm), atomic (trùng từng phép SQL, cho điểm từng phần). Student Qwen2.5-Coder 0,5B/1,5B/3B; 2×A6000; dưới 2 ngày cho 3B. 3B đạt 67,73% BIRD dev, 85% Spider. GRPO thêm khoảng 4–5 điểm so với chỉ SFT; bỏ reward atomic giảm 3,26 điểm, bỏ memory giảm 2,22 điểm. Reward atomic cần SQL gold. **Dùng làm mẫu cho bước GRPO mở rộng**: thay reward atomic (cần gold) bằng phạt vi phạm ontology (không cần gold).
- **Smaller Models, Better Rejects** (arXiv 2609.38987, LinkedIn): Student 7B–72B, bài toán code và toán. Câu xấu từ mô hình nhỏ hơn đã đóng băng tốt hơn câu xấu của chính Student; trộn càng nhiều câu xấu từ mô hình nhỏ càng tốt; câu xấu có xác suất thấp dưới mô hình tham chiếu tốt hơn. Câu xấu ở đây được kiểm là sai bằng unit test hoặc đáp án. **Tác động đến đề tài**: thêm nhánh D-small; cần kiểm câu xấu sửa tối thiểu (rất gần câu tốt) có bị "dính" quá chặt với mô hình tham chiếu không, nên báo cả trường hợp trộn với câu xấu từ mô hình nhỏ.
- **Survey KD và Dataset Distillation cho LLM** (arXiv 2504.14772): tổng quan chung (chưng cất theo lời giải thích, nhiều Teacher, chọn và lọc dữ liệu, thước đo). Chỉ dùng cho phần tổng quan tài liệu.

**Khoảng trống chưa ai làm** (ứng viên điểm mới):
1. **Câu xấu nhắm theo ràng buộc ontology** cho DPO: câu xấu là bản sửa tối thiểu của câu tốt, vi phạm đúng một ràng buộc (thời gian, quan hệ không bắt buộc, chiều quan hệ, nghĩa quan hệ). Bài Hetionet chỉ dùng chiều quan hệ. Bài "Smaller Models, Better Rejects" cho thấy chọn câu xấu ảnh hưởng mạnh đến kết quả, nhưng chưa ai chọn câu xấu theo ràng buộc ngữ nghĩa.
2. **Ontology thay gold làm bộ lọc dữ liệu chưng cất**: các bài hiện tại lọc bằng thực thi so với gold, hoặc dùng LLM chấm.
3. **Chuỗi suy luận theo ontology**: mở rộng ý của Struct-SQL. Suy luận lần lượt: chọn quan hệ, kiểm tra khoảng thời gian, kiểm tra quan hệ bắt buộc, rồi mới viết Cypher.
4. **Reward dày theo ontology**: số vi phạm ontology làm reward trong GRPO, không cần gold. Mở rộng ý của FINER-SQL.

---

## 7. Ràng buộc ontology cho LLM trên đồ thị tri thức (tìm ngày 24/11/2026)

| Chỗ đặt ràng buộc | Bài | Ý chính | Ghi chú cho đề tài |
|---|---|---|---|
| Trong prompt | NLKGQ (arXiv 2609.14652) | Đưa đầy đủ ontology OWL vào prompt: SPARQL đúng 21/21 câu; bỏ phần chú thích còn 81%, chỉ giữ cấu trúc còn 5% | Với Qwen 7B, thẻ ontology trong prompt bằng placebo (mục 2.4 báo cáo). Không dùng làm chỗ chính |
| Khi sinh (ràng buộc giải mã) | **Graph-constrained Reasoning, GCR** (Luo và cộng sự, ICML 2025; github.com/RManLuo/graph-constrained-reasoning) | Đổi đồ thị thành cây tiền tố (KG-Trie), chỉ cho LLM sinh các đường đi có thật trong đồ thị; tổng quát hóa sang đồ thị chưa thấy không cần train lại | Ràng buộc cứng nhưng cần can thiệp từng token khi chạy. Có thể làm phần mở rộng cho Student |
| Suy luận theo ontology | **Ontology-Guided Reverse Thinking, ORT** (Liu và cộng sự, ACL 2025) | Lập đường đi trên ontology (nhãn) từ mục tiêu ngược về điều kiện, rồi mới truy xuất | Chỉ dùng lúc chạy, không train |
| Sinh truy vấn theo ràng buộc | UniQGen (arXiv 2605.00845) | Bảng ràng buộc rút từ câu hỏi và đồ thị con; agent LLM tìm kiếm; Chase & Backchase cho truy vấn đầy đủ và tối thiểu. Freebase, cả Cypher và SPARQL | Không train; khoảng 40 giây mỗi câu |
| Kiểm sau khi sinh | CYGNET; CypherGuard; Ozsoy (arXiv 2605.10318, lọc theo ngữ pháp và schema) | Kiểm cú pháp và schema, lọc hoặc sửa | Lọc mạnh tay làm tăng số câu trả rỗng |
| **Độ tin cậy của bộ kiểm ontology** | **What Does an Ontology Catch?** (Orzechowski, Tawfiq, Kosciolek; arXiv 2610.37809, 10/2026) | So 3 nguồn ontology: viết tay, LLM sinh, lấy từ dữ liệu. Ontology viết tay **báo nhầm câu đúng nhiều hơn** ontology lấy từ dữ liệu; cảnh báo trên câu trả lời thật chỉ chính xác hơn ngẫu nhiên một chút; phản hồi của bộ kiểm có thể **đẩy agent "sửa" câu vốn đúng** | Khớp với 42 câu bị làm hỏng do luật chiều đọc (mục 2.11 báo cáo). Ủng hộ việc dùng ontology lấy từ dữ liệu và chỉ dùng luật có độ chính xác cao |
| Ràng buộc trong train (DPO) | Yang và cộng sự 2026 (Hetionet) | Câu xấu là câu sai chiều quan hệ | Chỉ một ràng buộc mức schema |
| Ràng buộc trong train (reward mức schema, SQL) | **Reasoning-SQL** (Pourreza và cộng sự; COLM 2025; arXiv 2503.23157) | GRPO với reward ghép nhiều phần: thực thi, cú pháp, **schema linking** (độ trùng các bảng/cột dùng so với gold), n-gram, LLM chấm. 72,78% trên BIRD | Tiền lệ cho reward mức schema. Cần gold |
| Ràng buộc trong train (reward cấu trúc, Cypher) | **STRuCT-LLM** (Novo Nordisk; ICLR 2026; arXiv 2506.21575) | GRPO cho SQL và Cypher; reward Cypher là khoảng cách sửa đồ thị giữa đồ thị con của câu sinh và của gold | Cần gold; 32 GPU H100 |
| Ràng buộc trong tìm kiếm (KBQA kinh điển) | **Pangu** (Gu, Deng, Su; ACL 2023, giải bài báo xuất sắc; github.com/dki-lab/pangu) | Agent ký hiệu chỉ đề xuất kế hoạch hợp lệ với đồ thị; LM chỉ chấm điểm, không sinh. Đúng cú pháp và đúng đồ thị là nhờ cách tìm kiếm | Ràng buộc cứng, không train mô hình sinh |
| Học ontology qua SFT | FIRESPARQL (arXiv 2508.10467) | SFT trên cặp câu hỏi–SPARQL để mô hình học ontology của đồ thị học thuật; thêm lớp sửa cú pháp | Ontology chỉ học gián tiếp |
| Ràng buộc trong train (reward học tăng cường, mức ontology, không cần gold) | Không tìm thấy | Chưa thấy bài nào dùng vi phạm ontology (OWL, SHACL, luật ngữ nghĩa) làm reward | **Khoảng trống** |

---

## 8. Kết luận hiện tại

- Trên CypherBench, chưa có phương pháp ít tài nguyên nào vượt 60% mà test trên đồ thị chưa thấy.
- Ứng viên Teacher tốt nhất: **Yang và cộng sự 2026 (Hetionet)**, đang chờ tác giả gửi dữ liệu.
- Việc tiếp theo: đọc **DistilCypherGPT** để định vị điểm mới của đề tài.
