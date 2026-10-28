# Dataset cho SER

## 1. Hai dataset được dùng nhiều nhất trong các bài 2024–2026

Đếm trên 90 bài (trong 196 bài đã sàng) có tóm tắt trong OpenAlex:

| Dataset | Số bài nhắc tới | Tỉ lệ |
|---|---|---|
| **IEMOCAP** | 20 | 22% |
| **MSP-Podcast** | 15 | 17% |
| EmoDB (Berlin) | 7 | 8% |
| CREMA-D | 5 | 6% |
| RAVDESS, MELD, MSP-IMPROV | 4 mỗi bộ | 4% |

→ Nhiều khả năng **2 dataset thầy gợi ý là IEMOCAP và MSP-Podcast** (cần nhóm xác nhận lại với ghi chép trên lớp).

| | IEMOCAP | MSP-Podcast |
|---|---|---|
| Ngôn ngữ | Tiếng Anh | Tiếng Anh |
| Kiểu dữ liệu | Diễn viên đóng hội thoại (kịch bản + ứng tác), 10 người nói, ~12 giờ | Đoạn trích podcast tự nhiên, rất nhiều người nói |
| Nhãn | Cảm xúc rời rạc + arousal/valence/dominance | Cảm xúc rời rạc + arousal/valence/dominance |
| Cách lấy | Gửi đơn xin quyền tới USC SAIL (miễn phí cho học thuật) | Ký thỏa thuận license học thuật với MSP Lab, UT Dallas |
| Protocol phổ biến | 4 lớp (gộp happy+excited), leave-one-session-out | Chia train/dev/test chính thức; dùng trong Interspeech 2025 Challenge |
| Trong danh sách đọc | EmoBox, Vesper, CARE, SECap, C²SER, EmotionThinker | Charting 15 Years, EmotionThinker, Interspeech 2025 Challenge |

Nếu chưa xin được quyền kịp: **RAVDESS** (CC BY-NC-SA) và **CREMA-D** (ODbL) tải được ngay, tiếng Anh, diễn viên đóng.

Gợi ý dùng: train/đánh giá trên IEMOCAP hoặc MSP-Podcast để **so sánh trực tiếp với số trong các paper**, rồi chuyển sang ViSEC để đo khả năng chuyển giao sang tiếng Việt.

## 2. Dataset cảm xúc giọng nói tiếng Việt

Kiểm tra lại ngày 25/10/2026 (HF API, GitHub, web); bổ sung VESC và ViMER-Tri ngày 29/10/2026.

| Dataset | Link | Trạng thái | Quy mô | Dùng cho |
|---|---|---|---|---|
| **ViSEC** (ICASSP 2024) | [Dennis290/ViSEC](https://huggingface.co/datasets/Dennis290/ViSEC) · mirror [Vinh727/HusTep_ViSEC](https://huggingface.co/datasets/Vinh727/HusTep_ViSEC) | ✅ Công khai, CC-BY-4.0, **đã tải** (`data/visec/`) | 5.280 câu, 147 người nói, 3,18 giờ, 4 lớp; 1 người nói chiếm 42% | Train/test chính, demo |
| SentiV | [ducdatit2002/sentiv](https://huggingface.co/ducdatit2002/sentiv) | 🟡 Phải bấm "Request access", CC-BY-NC-4.0 | ~1,8 GB, 6 lớp, audio + text | Test chéo dataset |
| VLSP 2025 ASR/SER | [vlsp.org.vn/vlsp2025](https://vlsp.org.vn/vlsp2025) · [overview](https://aclanthology.org/2025.vlsp-1.1) | 🟡 Đăng ký, chỉ nghiên cứu | 2 lớp (neutral/negative) | Số liệu so sánh từ các đội thi |
| basis-ai/basis-global-emotions | [HF](https://huggingface.co/datasets/basis-ai/basis-global-emotions) | 🟡 Gated, không xem được mô tả | 100K–1M mẫu, rất nhiều ngôn ngữ | Chưa rõ có tiếng Việt thật hay giọng tổng hợp → cần xin quyền để kiểm tra |
| emotion-tts-vietnamese-sample | [slexisvn/…](https://huggingface.co/datasets/slexisvn/emotion-tts-vietnamese-sample) | ✅ Công khai, không ghi license | 1–10K mẫu | ⚠️ Có thể là giọng TTS tổng hợp, chỉ dùng thử |
| VESC (OrionNet, CSA 2025, Springer LNEE 2026) | [bài báo](https://link.springer.com/chapter/10.1007/978-981-95-7896-2_21) · [Google Drive](https://drive.google.com/drive/folders/1PDHLBbtwxEMXqjMntgAVthi-qRuHVOB-) (link trong bài, chưa tải, chưa rõ license) | 🟡 Có link, chưa kiểm tra | 904 đoạn, ~72 phút, 78 người nói, lấy từ phim và TV | Ứng viên làm **tập test chéo** (người nói và nguồn khác ViSEC). Bài báo đạt 95% accuracy bằng CNN nhỏ, nên cần kiểm tra cách chia |
| ViMER-Tri (RIVF 2025) | [doi](https://doi.org/10.1109/rivf68649.2025.11365050) | ❌ Chưa thấy công bố dữ liệu | Ba phương thức (văn bản, giọng, mặt), có tập con chia theo người nói | Trích dẫn |
| BKEmo (ĐH Bách khoa HN, 2016–2018) | Chỉ có bài báo | ❌ Không thấy link tải | 4 lớp | Trích dẫn; muốn dùng phải liên hệ tác giả |
| VNEMOS (ICDV 2024) | Chỉ có bài báo | ❌ | 250 mẫu, 5 lớp | Trích dẫn |
| Dataset của arXiv 2604.01711 | Chỉ có bài báo | ❌ Chưa thấy công bố | 2.764 đoạn, 3 lớp | Trích dẫn |

Dataset văn bản (không phải giọng nói, chỉ dùng nếu làm hướng speech + text): GreenNode/emotion-vn, huyleit/vietnamese-social-emotion, ViGoEmotions.

## 3. Việc cần làm

- [ ] Xác nhận với ghi chép trên lớp: 2 dataset thầy gợi ý có đúng là IEMOCAP và MSP-Podcast không
- [ ] Gửi đơn xin IEMOCAP (USC SAIL) và license MSP-Podcast càng sớm càng tốt (có thể mất vài ngày đến vài tuần)
- [ ] Bấm "Request access" SentiV và basis-global-emotions trên Hugging Face
- [ ] Sao lưu ViSEC lên Drive của nhóm
