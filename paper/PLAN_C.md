# Kế hoạch hướng C: mở rộng sang nhiều bộ dữ liệu (bản nháp 28/11/2026, chưa duyệt, chưa tốn GPU)

## Câu hỏi
Hai phát hiện trên ViSEC có lặp lại ở bộ dữ liệu khác không?
1. **Tính bổ sung có đối chứng:** ghép encoder hướng cảm xúc với encoder pretrain đúng ngôn ngữ có hơn encoder mạnh hơn, **và hơn ensemble hai seed của cùng encoder** (đối chứng ở PILOT_AB.md)?
2. **Độ bất ổn do seed:** với các so sánh hay gặp trong SER (ghép so với model đơn, sửa phần đệm, chọn encoder), bao nhiêu phần trăm kết luận từ **một** seed bị đảo khi thêm seed?

Nếu cả hai lặp lại trên 3–4 bộ, paper chuyển từ "case study tiếng Việt" thành kết luận về cách đánh giá SER trên dữ liệu nhỏ. Nếu không lặp lại, đó cũng là kết quả đáng báo cáo (ViSEC là trường hợp đặc biệt vì speaker 0).

## Ràng buộc lớn nhất: dữ liệu ExHuBERT đã thấy
ExHuBERT được fine-tune trên **EmoSet++ (37 bộ, 15 ngôn ngữ)**, trong đó có ít nhất EMO-DB, IEMOCAP, eNTERFACE, DEMoS, EmoFilm, MELD, **MES (tiếng Trung)** (ghi chú [03_ExHuBERT.md](../literature/summaries/03_ExHuBERT.md)). Đánh giá trên bộ đã thấy thì encoder cảm xúc được lợi bất công, và mọi kết luận về tính bổ sung đều lệch.
- **Bước 0 (bắt buộc, không tốn GPU):** lấy danh sách đủ 37 bộ trong `supp-mat.pdf` (HF `amiriparian/ExHuBERT`), loại mọi bộ trùng.
- Paper ExHuBERT đã dùng 6 bộ **ngoài** EmoSet++ để test: AESI, ASVP-ESD, JL-Corpus, MLEnd, SyntAct, VIVAE. Đây là nguồn ứng viên sạch đầu tiên, nhưng phải kiểm tra từng bộ có đủ người nói để chia theo người nói không.

## Ứng viên (cần kiểm tra ở bước 0)
| Bộ | Ngôn ngữ | Vì sao cân nhắc | Cần kiểm tra |
|---|---|---|---|
| ViSEC | Việt | đã có | — |
| CREMA-D | Anh | 91 người nói, công khai, ứng viên SER phổ biến | có trong EmoSet++ không (nhiều khả năng **có**) |
| RAVDESS | Anh | 24 diễn viên, công khai | như trên |
| MLEnd | Anh | ngoài EmoSet++, nhiều người nói | giấy phép, nhãn cảm xúc, số người nói |
| ASVP-ESD | nhiều | ngoài EmoSet++ | có ID người nói không |
| JL-Corpus | Anh (NZ) | ngoài EmoSet++ | chỉ 4 người nói, nhiều khả năng **loại** |
| Bộ tiếng có thanh điệu (Trung, Thái, Quảng Đông) ngoài EmoSet++ | — | để nối với câu chuyện tiếng Việt | tìm ở bước 0; MES đã bị loại |

Mỗi bộ cần một encoder pretrain **đúng ngôn ngữ** cùng kiến trúc wav2vec2-base (tiếng Anh: `facebook/wav2vec2-base`; ngôn ngữ khác: tìm ở bước 0). Nếu không có, chỉ dùng bộ đó cho câu hỏi 2.

## Kết quả bước 0 (29/11)

**Danh sách đủ EmoSet++** (bảng 1, supp-mat của ExHuBERT, `huggingface.co/amiriparian/ExHuBERT/supp-mat.pdf`): ABC, AD, BES (Miến Điện), CASIA, CVE (Trung), DEMoS, DES, EA-ACT, EA-BMW, EA-WSJ, EMO-DB, eNTERFACE, EU-EV, EmoFilm, EmotiW-2014, FAU Aibo, GEMEP, GVESS, IEMOCAP, MELD, MES (Trung), PPMMK, SIMIS, SmartKom, SUSAS, TurkishEmo, TESS, EU-EmoSS, **CREMA-D, RAVDESS**, ShEMO (Ba Tư), SAVEE, URDU, SUBESCO (Bangla), MESD (Tây Ban Nha), EMOVO (Ý), **ESD (Trung + Anh)**. Mọi bộ SER phổ biến tiếng Anh và tiếng Trung công khai đều đã nằm trong đó.

**Ứng viên sạch tìm được:**
| Bộ | Ngôn ngữ | Người nói | Truy cập | Encoder wav2vec2-base đúng ngôn ngữ | Đánh giá |
|---|---|---|---|---|---|
| **THAI-SER** (`airesearch/thai-ser`) | Thái (**có thanh điệu**) | 200 diễn viên | Công khai, CC BY-SA 4.0, không gated; 27.854 câu, 41,6 giờ, 12,7 GB (4 micro) | **Không có** (chỉ có XLS-R large fine-tune ASR) | Dùng được ngay; nhãn neutral/anger/happiness/sadness (+ frustration, bỏ) |
| **JTES** | Nhật | 100 (50 nam, 50 nữ) | Phải xin (Đại học Tohoku), điều khoản chưa rõ | `rinna/japanese-wav2vec2-base` (Apache-2.0; API báo cần đăng nhập) | Khớp nhất: đúng 4 lớp như ViSEC, 20.000 câu |
| **MSP-Podcast** | Anh (tự nhiên) | > 3.600 | Giấy phép học thuật miễn phí, **trường phải ký** | `facebook/wav2vec2-base` | Rất lớn (409 giờ), phải lấy mẫu con |
| Tiếng Trung | — | — | Không tìm được bộ công khai, nhiều người nói, ngoài EmoSet++ | `TencentGameMate/chinese-wav2vec2-base` (MIT) có sẵn | Bỏ |

**Hệ quả:**
- Chỉ THAI-SER dùng được ngay. Nó thiếu encoder base tiếng Thái, nên với THAI-SER đối chứng "đúng ngôn ngữ" không làm được; cặp encoder sẽ là ExHuBERT + `facebook/wav2vec2-base` (cùng kiến trúc với ViSEC) và chỉ trả lời câu hỏi 1 (ghép so với model mạnh hơn và so với ensemble cùng encoder) và câu hỏi 2 (seed).
- THAI-SER lớn gấp 13 lần ViSEC: lấy mẫu con **trước khi xem kết quả**, ví dụ tối đa 6 câu mỗi người nói × lớp, micro `mic_clip`, khoảng 4.000–5.000 câu, để chi phí GPU ngang ViSEC.
- Bộ thứ hai phải là JTES hoặc MSP-Podcast, cả hai cần người dùng xin quyền. Điểm dừng "≥ 2 bộ sạch" vì vậy phụ thuộc vào việc xin được dữ liệu.

## Thiết kế (giữ nguyên protocol ViSEC)
- 5 fold theo người nói; số epoch cố định chọn một lần trên một fold như ViSEC; UA gộp; bootstrap theo người nói; tiêu chí "A hơn B" như PROPOSAL 3.6.
- Mỗi bộ: B1 (ExHuBERT, `masked_mean`) và B2 (wav2vec2 đúng ngôn ngữ, không đệm), **3 seed**; B3 và ensemble hai seed cùng encoder tính từ dự đoán, không tốn GPU. Bản đệm (B0, B0') chỉ chạy nếu còn quota.
- Câu hỏi 2: đếm, trên mọi cặp so sánh × mọi bộ, tỉ lệ seed đơn cho kết luận khác kết luận 3 seed (theo quy tắc 3.6).

## Chi phí ước tính (theo thời gian đã đo trên ViSEC)
- ViSEC, B1 + B2, một seed: khoảng 9 giờ T4 (B0, B0', B1, B2 mất khoảng 15 giờ). Giả định tỉ lệ thuận với tổng thời lượng âm thanh.
- CREMA-D (~5 giờ âm thanh) ~15 giờ/seed; RAVDESS (~1,5 giờ) ~4 giờ/seed; bộ nhỏ ~2 giờ/seed.
- 3 bộ mới × 3 seed: khoảng **60–80 giờ GPU**, tức khoảng 1,5 tuần với 2 tài khoản (30 giờ/tuần mỗi tài khoản), cộng 1 lượt chạy thử nhỏ mỗi bộ.

## Lịch (hạn Interspeech 2027 dự kiến 9/2, cần xác nhận trên trang chính thức)
| Thời gian | Việc |
|---|---|
| 29/11–3/12 | Bước 0: danh sách EmoSet++, chọn 2–3 bộ, tải dữ liệu, viết loader + chia fold, chạy thử nhỏ trên CPU/GPU |
| 30/11–1/12 | Đợt seed 3, 4 trên ViSEC xong (đang chạy) |
| 4–20/12 | GPU: 3 bộ × 3 seed |
| 21–31/12 | Phân tích, cập nhật bảng và hình |
| 1/1–8/2 | Viết, review nội bộ, nộp |

## Điểm dừng
- Sau bước 0: nếu không có ít nhất **2 bộ sạch** (ngoài EmoSet++, ≥ 20 người nói, có encoder đúng ngôn ngữ), bỏ hướng C, viết bài 4 trang trên ViSEC (hướng 2).
- Sau bộ đầu tiên: nếu protocol chạy không ổn định, dừng lại xem trước khi tốn GPU cho các bộ sau.
