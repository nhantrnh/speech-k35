# Tìm tài liệu có hệ thống: Speech Emotion Recognition 2021–2026

Mục tiêu: tìm bài SER ở venue A/A\*/Q1/Q2 **trước**, đọc, rút ra khoảng trống, **sau đó** mới đề xuất. Không chọn bài theo ý tưởng có sẵn.

## Bước 1: Thu thập (đã làm 25/10/2026)

| Nguồn | Phạm vi | Cách lấy |
|---|---|---|
| ISCA Archive (mục lục chính thức) | Interspeech 2021–2026 | Tiêu đề hoặc tên session chứa emotion/affect/paralinguistic/sentiment/arousal/valence |
| OpenAlex | 30 venue khác (danh sách trong `scripts/01_openalex_collect.py`, `03_…`) | Tiêu đề chứa emotion/affective/arousal/valence/paralinguistic **và** tiêu đề/tóm tắt có speech/audio/vocal/prosody/IEMOCAP… |

Hạng venue:
- **Hội nghị: tra trực tiếp CORE2023** trên portal.core.edu.au. A\*: ACL, EMNLP, AAAI, IJCAI, ACM MM, NeurIPS, ICLR, ICML. A: Interspeech, NAACL. **Loại:** ICASSP (B), ICMI (B), ACII (C).
- **Tạp chí: chưa xác minh được quartile** (Scimago chặn truy cập tự động). Cần tra tay trên scimagojr.com. IEEE Access và EURASIP JASMP xếp vào nhóm dè dặt, không đưa vào danh sách đọc.

## Bước 2: Lọc (tự động, `scripts/04_build_candidates.py`)

- Bỏ venue dưới chuẩn (ICASSP), bỏ bài chỉ về tổng hợp/chuyển đổi giọng, bỏ bài không phải nhận dạng/biểu diễn/benchmark.
- Kết quả: **974 bài** trong `candidates.csv` (venue, hạng, năm, trích dẫn, tóm tắt, nhãn hướng).
- Gắn nhãn hướng nghiên cứu bằng từ khóa trên tiêu đề + tóm tắt → `direction_counts_by_year.csv`. Một bài có thể nhiều nhãn.

## Bước 3: Sàng tiêu đề, chỉ giữ 2024–2026 (`scripts/06_title_screening.py` → `screened_2024_2026.csv`)

- 466 bài 2024–2026 (đã bỏ IEEE Access, EURASIP JASMP) → **196 bài SER lấy âm thanh làm trung tâm**, chia 13 chủ đề. Chủ đề được gom **sau khi** đọc toàn bộ tiêu đề.
- Bị loại: ERC thiên về văn bản, nhận dạng qua mặt/EEG, cảm xúc âm nhạc, tác vụ khác (trầm cảm, sarcasm…), nghiên cứu cảm nhận của người nghe, TTS.
- Hạng venue có nguồn tra: `venue_ranks.csv`.

## Bước 4: Danh sách đọc → [reading_list.md](reading_list.md)

11 bài A\*/A/Q1, đều có PDF + code (4 bài A\*). PDF tải về `papers/reading_list/` (không đưa lên git).

## Bước 5: Tóm tắt từng bài → `summaries/01…11`

Mỗi bài đọc toàn văn, viết theo template của thầy (8 mục). Mục 8 mỗi file ghi chỗ cần đối chiếu lại với PDF.

## Bước 6: Khoảng trống và hướng đóng góp → [gaps_and_contributions.md](gaps_and_contributions.md)

Dataset (IEMOCAP, MSP-Podcast, tiếng Việt): [datasets.md](datasets.md).

## Bước 7: Tìm lại nhiều nguồn (29/10/2026) → `scripts/07_lit_search.py`

Port từ công cụ tìm tài liệu của luận văn:
- tìm theo từ khoá ở 4 nguồn (OpenAlex, Semantic Scholar, Crossref, arXiv);
- lần theo trích dẫn xuôi và ngược từ các bài hạt giống trong `lit_seeds.json`.

Kết quả: 2.309 bài, trong đó 1.477 bài liên quan (`raw/lit_search_2026-10-29.md`). 8 truy vấn trên Semantic Scholar bị giới hạn tốc độ (HTTP 429).

## Bước 8: Chọn bài theo quy tắc → [top5_methods.md](top5_methods.md), `scripts/08_score_directions.py`

- **Phần A ("thế giới làm tốt nhất bằng gì", 2 bài):** chọn theo bằng chứng bên ngoài: hướng của các đội dẫn đầu Interspeech 2025 Challenge, và hướng lớn tăng nhanh nhất.
- **Phần B ("cái gì giải vấn đề tiếng Việt", 3 bài):** chấm 13 hướng bằng công thức P + A + R viết sẵn.
- **Kết quả:** ExHuBERT, EmotionThinker, Emo-DNA, PCM, SAILER, cộng emotion2vec làm bài bổ sung.

## Bước 9: Phân tích sâu và bản nộp

- Phân tích chéo (độ mạnh bằng chứng, cái gì thật sự tạo ra kết quả): [analysis_top5.md](analysis_top5.md).
- **Bản nộp Phần 1 của báo cáo:** [report_part1_papers.md](report_part1_papers.md).

## Giới hạn đã biết

- Sàng ở mức **tiêu đề** (tóm tắt chỉ đọc cho bài tiêu biểu); có thể sót bài liên quan.
- Interspeech 2026 chưa có trong OpenAlex: chỉ có tiêu đề, không có tóm tắt, trích dẫn.
- OpenAlex có ít bài ICLR/ICML; các bài A\* ở NeurIPS/ICML/ICLR được bổ sung bằng tìm kiếm web. Chưa lấy được IEEE TNNLS (hết ngân sách API miễn phí).
- Quartile tạp chí chưa tra trực tiếp trên Scimago.
- `scripts/05_build_shortlist.py`, `shortlist.csv`, `candidates.csv` là bước trung gian theo từ khóa (2021–2026), giữ lại để tái lập.
