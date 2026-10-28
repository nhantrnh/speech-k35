# Danh sách bài đọc cho nhóm: Speech Emotion Recognition (2024–2026)

> **Cập nhật 29/10/2026: đây là danh sách 11 bài ban đầu.** Danh sách chính thức để nộp là 5 + 1 bài trong [top5_methods.md](top5_methods.md). Năm bài chính: ExHuBERT, EmotionThinker, Emo-DNA, PCM, SAILER; bài bổ sung: emotion2vec. Tóm tắt thêm: `summaries/12_EmoDNA.md`, `13_PCM.md`, `14_SAILER.md`, `15_emotion2vec.md`. Bản nộp: [report_part1_papers.md](report_part1_papers.md).

Chọn từ 196 bài SER đã sàng (xem `README.md`) cộng thêm các bài A\* ở NeurIPS/ICML/ICLR. Tiêu chí: venue A\*/A (CORE2023, đã xác minh) hoặc Q1, **có PDF miễn phí và có code chính thức**.

Mỗi bài đã có bản tóm tắt theo template của thầy trong `summaries/`: bài toán → gap → giải pháp → kết quả (data, metric, benchmark, cái gì work/không, vì sao) → ưu/nhược → take-away → future work → liên hệ đồ án. PDF nằm trong `papers/reading_list/`.

Khoảng trống và hướng đóng góp tổng hợp từ 11 bài: [gaps_and_contributions.md](gaps_and_contributions.md). Dataset: [datasets.md](datasets.md).

| # | Bài | Venue | Hạng | Chủ đề | Code | Chạy trên máy nhóm | Tóm tắt |
|---|---|---|---|---|---|---|---|
| 1 | EmoBox: Multilingual Multi-corpus SER Toolkit and Benchmark | Interspeech 2024 | A | Benchmark đa ngữ | [emo-box/EmoBox](https://github.com/emo-box/EmoBox) | ✅ CPU | [01](summaries/01_EmoBox.md) |
| 2 | Vesper: A Compact and Effective Pretrained Model for SER | IEEE TAC 2024 | Q1 | Model pretrain cho cảm xúc | [HappyColor/Vesper](https://github.com/HappyColor/Vesper) | ✅ CPU (nếu có checkpoint) | [02](summaries/02_Vesper.md) |
| 3 | ExHuBERT: HuBERT fine-tuned on 37 Emotion Datasets | Interspeech 2024 | A | Foundation model đa ngữ | [HF amiriparian/ExHuBERT](https://huggingface.co/amiriparian/ExHuBERT) | 🟡 CPU chậm | [03](summaries/03_ExHuBERT.md) |
| 4 | C²SER: Stable SER via Contextual Perception and Chain of Thought | IEEE/ACM TASLP, vol. 34 (2026?; cần xác minh trên IEEE Xplore) | Q1 | Audio LLM + CoT | [zxzhao0/C2SER](https://github.com/zxzhao0/C2SER) · [Emotion2Vec-S](https://huggingface.co/ASLP-lab/Emotion2Vec-S) | 🟡 LLM cần GPU; Emotion2Vec-S chạy CPU | [04](summaries/04_C2SER.md) |
| 5 | Charting 15 Years of Progress in Deep Learning for SER | IEEE TAC 2026 (theo OpenAlex; bản arXiv ghi "under review") | Q1 | Tái lập, đánh giá tiến bộ | [CHI-TUM/ser-progress-replication](https://github.com/CHI-TUM/ser-progress-replication) | 🟡 một phần | [05](summaries/05_Charting15Years.md) |
| 6 | SECap: Speech Emotion Captioning with LLM | AAAI 2024 | **A\*** | Mô tả cảm xúc bằng câu chữ | [thuhcsi/SECap](https://github.com/thuhcsi/SECap) | ❌ GPU (LLaMA-7B) | [06](summaries/06_SECap.md) |
| 7 | CARE: Content and Acoustic Representations for SER | IEEE/ACM TASLP 2025 | Q1 | Encoder SSL mới (2 nhánh ngữ nghĩa + âm học) + classifier nhẹ | [iiscleap/CARE](https://github.com/iiscleap/CARE) | ✅ CPU (chưa rõ có trọng số) | [07](summaries/07_CARE.md) |
| 8 | SER Evals: In-domain and Out-of-domain Benchmarking | Interspeech 2024 | A | Benchmark tổng quát hóa | [spaghettiSystems/serval](https://github.com/spaghettiSystems/serval) | ✅ CPU | [08](summaries/08_SERvals.md) |
| 9 | EmotionThinker: Prosody-Aware RL for Explainable Speech Emotion Reasoning | ICLR 2026 (oral) | **A\*** | Speech LLM suy luận, prosody | [dingdongwang/EmotionThinker](https://github.com/dingdongwang/EmotionThinker) | ❌ GPU ~24 GB | [09](summaries/09_EmotionThinker.md) |
| 10 | Emotion-LLaMA: Multimodal Emotion Recognition and Reasoning | NeurIPS 2024 | **A\*** | LLM đa phương thức | [ZebangCheng/Emotion-LLaMA](https://github.com/ZebangCheng/Emotion-LLaMA) | ❌ GPU (4×A100) | [10](summaries/10_EmotionLLaMA.md) |
| 11 | AffectGPT: Dataset, Model, Benchmark for Emotion Understanding with MLLMs | ICML 2025 (oral) | **A\*** | LLM đa phương thức, từ vựng mở | [zeroQiaoba/AffectGPT](https://github.com/zeroQiaoba/AffectGPT) | ❌ GPU (A100 80GB) | [11](summaries/11_AffectGPT.md) |

Hạng hội nghị: CORE2023, đã tra trực tiếp. Hạng Q1 tạp chí: qua trang tổng hợp, cần xác minh lại trên scimagojr.com.

Có PDF nhưng **không có code**, chỉ để trích dẫn: AlignCap (EMNLP 2024, A\*), Prosody as Supervision (ACL 2026, A\*), Emotion-Sensitive Neurons in LALMs (ACL 2026, A\*).

## Gợi ý chia bài cho nhóm

| Nhóm chủ đề | Bài |
|---|---|
| Đánh giá và benchmark | 1 EmoBox, 5 Charting 15 Years, 8 SER Evals |
| Biểu diễn / backbone | 2 Vesper, 3 ExHuBERT, 7 CARE |
| Audio LLM | 4 C²SER, 6 SECap, 9 EmotionThinker |
| LLM đa phương thức | 10 Emotion-LLaMA, 11 AffectGPT |

Lưu ý khi đọc: bản tóm tắt do model viết từ văn bản trích xuất. Mục 8 mỗi file liệt kê chỗ bảng bị vỡ hoặc số liệu không khớp, **cần đối chiếu lại với PDF** trước khi đưa số vào báo cáo.
