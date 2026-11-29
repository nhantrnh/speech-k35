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

## THAI-SER: protocol chốt trước khi chạy (bước 1, 29/11)

Theo paper THAI-SER (arXiv 2507.09618, mục 5) và metadata đọc trực tiếp từ `airesearch/thai-ser` (27.854 câu, 100 session, 200 diễn viên):
- **Dữ liệu:** chỉ 80 session studio (bỏ 20 session Zoom, như paper); nhãn = `majority_emo` (cảm xúc người nghe chấm, đúng nhãn paper dùng); giữ câu có `agreement ≥ 0,71` (ngưỡng của paper) và nhãn thuộc 4 lớp neutral/angry/happy/sad (bỏ frustrated, như baseline 4 lớp của paper). Âm thanh: micro ghi trong `audio_id` (`con`, condenser), đưa về 16 kHz mono.
- **Kết quả lọc:** 8.375 câu, 160 diễn viên, 80 session; neutral 3.339, happy 2.185, angry 1.588, sad 1.263; 84,8% câu có nhãn chấm trùng nhãn giao cho diễn viên. Mỗi diễn viên 19–98 câu (trung vị 50), 143/160 người có đủ 4 lớp. **Không có người nói áp đảo**, trái ngược hẳn ViSEC (speaker 0 chiếm 42%): đây là một điểm so sánh có giá trị.
- **Không lấy mẫu con:** 8.375 câu, khoảng 1,6 lần ViSEC về số câu.
- **Fold:** 5 fold `StratifiedGroupKFold` theo **session** (mỗi session 2 diễn viên, mỗi diễn viên đúng 1 session), nên vừa không trùng người nói vừa không trùng phòng thu/cuộc hội thoại. Validation 15% session trong phần train, rút theo seed như ViSEC.
- **Cặp encoder:** ExHuBERT (`masked_mean`, 4 epoch) + `facebook/wav2vec2-base` (không đệm, 9 epoch): giữ nguyên số epoch đã chốt trên ViSEC, không chọn lại.

**Kiểm tra pipeline (bước 2), tiêu chí chốt trước:**
1. Probe tuyến tính trên embedding đóng băng (wav2vec2-base và ExHuBERT, mean pooling, LogisticRegression cân bằng lớp) theo **đúng 8 fold theo session của paper**: UA phải ≥ 0,50. Mốc của paper: CNN-LSTM trên filterbank, 4 lớp, UA 0,626 ± 0,032.
2. Cùng probe với nhãn bị xáo trộn: UA trong 0,25 ± 0,03.
3. Sau khi fine-tune thật: B1, B2 không thấp hơn 0,626 − 0,05. Thấp hơn thì dừng tìm lỗi trước khi chạy seed tiếp.
4. Xuất 10 câu ngẫu nhiên mỗi lớp để người trong nhóm nghe thử (nhận cảm xúc qua giọng, không cần hiểu lời).

**Điều chỉnh protocol ngày 29/11/2026, trước khi tải âm thanh hay có bất kỳ số THAI-SER nào:**
- **Không tách validation** (`HOLDOUT=none` trong finetune_common.py): số epoch đã cố định và giữ epoch cuối, nên validation không chọn gì. Rút validation theo seed (như ViSEC) làm hai seed của cùng encoder train trên hai tập session khác nhau, khiến đối chứng "ensemble cùng encoder" không ngang hàng với "khác encoder cùng seed" (phát hiện trên ViSEC, code/results/matched_control.md). Thay đổi dòng "Validation 15% session…" ở trên.
- **Thêm vào bước kiểm pipeline, chỉ để tham khảo:** probe trên embedding đóng băng của `airesearch/wav2vec2-large-xlsr-53-th` (XLSR-53 fine-tune ASR tiếng Thái), chốt trước hai biến thể: tầng cuối và trung bình 24 tầng transformer (tầng cuối đã chuyên cho ASR; không chọn tầng sau khi thấy số). Lý do: trên ViSEC, ghép hai seed của wav2vec2-base tiếng Anh tăng ngang ghép ExHuBERT + wav2vec2-en (+0,012), nên cặp ExHuBERT + wav2vec2-en trên THAI-SER có thể cho Δ không phân biệt được. ~~Việc có đổi encoder thứ hai hay không được quyết sau bước kiểm pipeline, dựa trên số probe.~~ **Sửa lại cùng ngày, trước khi có số:** probe chạy trên đúng các session sẽ làm tập test của fine-tune, nên chọn encoder theo số probe là chọn trên test; ngoài ra XLSR-53 (large, khoảng 300M) so với wav2vec2-base (95M) lẫn yếu tố kích thước với ngôn ngữ. Vì vậy chốt luôn từ bây giờ, không phụ thuộc số probe:
  - **Cặp chính giữ nguyên:** ExHuBERT + `facebook/wav2vec2-base`, 3 seed, như protocol gốc. Nếu trên THAI-SER ghép hai seed của wav2vec2-base cũng tăng ngang ghép khác encoder, kết quả được báo là "không phân biệt được" theo quy tắc Δ ở mục dưới; đó là một kết quả hợp lệ, không phải lý do để đổi encoder.
  - **Số probe của XLSR-53-th** chỉ được báo như mô tả trong bài (encoder tiếng Thái đóng băng đạt bao nhiêu), không dùng để chọn gì.
  - **Cặp phụ ExHuBERT + XLSR-53-th** chỉ chạy nếu còn quota sau cặp chính; quyết định chạy hay không dựa trên quota, không dựa trên số probe hay số fine-tune của cặp chính. Nếu chạy thì báo đầy đủ như cặp chính và ghi rõ là phân tích bổ sung.

**Kết quả bước 2 (29/11, kernel `nguyennn2603/speech-k35-th-probe`, commit `ad4a79a`; chưa fine-tune gì):**
- Probe đạt cả hai tiêu chí: wav2vec2-base UA 0,808 ± 0,046, ExHuBERT 0,841 ± 0,030; xáo nhãn 0,251 và 0,250. Tham khảo: XLSR-53-th tầng cuối 0,827, trung bình tầng 0,876 ([thaiser_probe_summary.csv](../code/results/thaiser_probe_summary.csv)).
- Dữ liệu: 8.375 câu, trung vị 4,40 s (tối đa 88,9 s), 23% câu dưới 3 s; tổng 11,8 giờ.
- **Lộ nội dung** (kiểm vì probe cao bất thường so với mốc 0,626 của paper; [thaiser_leakage.md](../code/results/thaiser_leakage.md)):
  - **Đính chính (29/11, sau review độc lập):** bản kiểm đầu tiên kết luận sai rằng phần đọc kịch bản lộ nội dung. Phép kiểm đã dùng mã trong tên file (`scriptN_t_E…`), mà chữ số `E` chính là ô cảm xúc được giao (1 neutral, 2 angry, 3 happy, 4 sad, 5 frustrated), tức là đọc nhãn từ tên file. Thực tế phần kịch bản chỉ có **3 câu thoại** (`script_sent`), mỗi câu được đọc với đủ mọi cảm xúc, nên lời nói tiết lộ rất ít về nhãn (baseline theo câu có hiệu chỉnh tần suất lớp đạt UA 0,31, so với 0,25 ngẫu nhiên).
  - **Phần ứng tác lộ thật:** 15 tình huống, 30 vai (`situation_desc`); mỗi vai gần như gắn một cảm xúc và lặp ở nhiều session. Không nghe âm thanh, chỉ biết vai đã đạt UA khoảng 0,92 trên 8 fold của paper; chia theo session (cả protocol của paper THAI-SER) không ngăn được.
- **Hệ quả:** phải tách nội dung cho phần ứng tác **trước khi fine-tune**. Thay đổi này do phép kiểm metadata gây ra, nhưng phép kiểm được làm sau khi thấy số probe: ghi rõ điều đó trong bài.

**Cách chia, chốt 29/11 trước mọi lần fine-tune THAI-SER (người dùng chọn "chỉ tách nội dung cho phần ứng tác"; thay cho bản "tách cả session lẫn nội dung cho mọi câu" viết trước đó cùng ngày, chưa chạy):**
- **Nhóm session** = cột `fold` hiện có (5 fold theo session). **Nhóm nội dung** = 15 tình huống ứng tác (`impro1`–`impro15` trong `audio_id`), chia vào 5 phần; câu kịch bản không thuộc phần nào.
- **Fold k (k = 0..4):** test = câu có session thuộc nhóm k **và** (là câu kịch bản **hoặc** tình huống thuộc phần k); train = câu có session **không** thuộc nhóm k **và** (là câu kịch bản **hoặc** tình huống **không** thuộc phần k); câu còn lại không dùng ở fold k. Test không trùng người nói, session hay tình huống ứng tác với train; câu kịch bản (3 câu thoại, đủ mọi cảm xúc) được phép có ở cả hai bên.
- **Chia 15 tình huống vào 5 phần:** thử 10.000 cách chia ngẫu nhiên hợp lệ (`default_rng(0)`, mỗi phần ít nhất một tình huống); chọn cách có số câu của lớp ít nhất trong tập test, lấy nhỏ nhất qua 5 fold, lớn nhất; hoà thì chọn cách có tập train nhỏ nhất (qua 5 fold) lớn nhất. Chỉ dùng nhãn và metadata.
- **Chỉ số:** UA gộp trên hợp của 5 tập test; bootstrap theo người nói. Quy tắc Δ và "A hơn B" quyết định trên **toàn bộ tập test** (80% là câu kịch bản). UA riêng phần kịch bản và riêng phần ứng tác chỉ để mô tả, chỉ báo gộp qua 5 fold, không báo từng fold, vì phần ứng tác của vài fold thiếu hẳn một lớp (939 câu, mỗi lớp từ 2–3 tình huống).
- **Vận hành:** mọi kernel của một cấu hình được dựng từ cùng một commit, để script gộp (45) nhận cùng cấu hình. Kiểm tra trước khi fine-tune: baseline theo vai/tình huống (không dùng mã trong tên file) phải về mức ngẫu nhiên trên phần ứng tác của tập test.
- Các phần khác giữ nguyên: HOLDOUT=none, KEEP=last, ExHuBERT `masked_mean` 4 epoch, wav2vec2-base không đệm 9 epoch, 3 seed, quy tắc Δ ở mục dưới.

## Quy tắc báo cáo đối chứng "ensemble cùng encoder" (chốt 29/11, trước khi có số THAI-SER và trước khi phân tích seed 3, 4 của ViSEC)

Đối chứng này nảy ra **sau** khi đã thấy kết quả 3 seed của ViSEC (PILOT_AB, hậu kiểm). Với ViSEC seed 42, 1, 2 nó là phân tích hồi cứu; với ViSEC 5 seed và THAI-SER, quy tắc dưới đây cố định từ bây giờ. Ghi nhận: khi kiểm tra mã thoát, log fold 0 của seed 3 và 4 (ViSEC) có in UA từng job; chưa có phân tích nào trên các số đó.

- **Mức tăng khác encoder** `g_cross(s)`: với mỗi seed s, trung bình xác suất (trọng số bằng nhau) của ExHuBERT và wav2vec 2.0 cùng seed s, trừ UA gộp của **model tốt hơn trong cặp**, tính riêng trên từng góc nhìn (toàn bộ; ViSEC: bỏ speaker 0, fold 0, 2, 3, 4) trên cùng tập câu.
- **Mức tăng cùng encoder** `g_same(e, s, s')`: với mỗi encoder e và **mọi cặp seed** s < s' (5 seed: 10 cặp mỗi encoder), trung bình xác suất của hai lần chạy, trừ UA của model tốt hơn trong cặp, cùng cách tính và cùng góc nhìn.
- **Đại lượng chính:** `Δ = mean_s g_cross(s) − mean_{e,s,s'} g_same(e, s, s')`.
- **Độ bất định:** bootstrap ghép cặp theo người nói (1.000 lần, rng seed 0): mỗi lần lấy mẫu lại người nói, tính lại **mọi** g_cross và g_same trên cùng mẫu, rồi tính Δ; KTC 95% theo phân vị. Báo cáo thêm từng g_cross(s), phân bố của g_same (min, trung vị, max).
- **Kết luận "khác encoder bổ sung hơn ensemble cùng encoder"** chỉ khi Δ > 0 trên mọi góc nhìn **và** KTC 95% của Δ trên toàn bộ dữ liệu nằm trên 0. Trường hợp khác viết "không phân biệt được".
- Encoder dùng cho g_same: ViSEC: ExHuBERT và wav2vec2-base-vi (đối chứng phụ: wav2vec2-base tiếng Anh, 3 seed); THAI-SER: ExHuBERT và wav2vec2-base tiếng Anh.


**Phát hiện sau review Draft 5 (29/11, hậu kiểm; [ensemble_vs_ensemble.md](../code/results/ensemble_vs_ensemble.md)):** Δ chốt trước so mỗi bản ghép với **model tốt hơn trong cặp**. Với hai lần chạy cùng encoder, model tốt hơn là lần chạy may mắn hơn (wav2vec2-vi: E[max] − TB = +0,009), nên g_same bị kéo xuống và Δ bị phóng đại. So thẳng bản ghép với bản ghép cùng cỡ (2 model): (ExHuBERT + vi) − (2 seed vi) = +0,0035 [−0,004; +0,021] toàn bộ, +0,010 [−0,001; +0,022] bỏ speaker 0; ghép 2 seed vi − 1 seed vi = +0,009 [+0,007; +0,012]. Phần lớn mức tăng của ghép khác encoder là mức tăng của ghép nói chung. Δ chốt trước vẫn báo đúng như đã chốt, nhưng không còn là bằng chứng chính cho tính bổ sung.

**Phép so bản ghép cùng cỡ cho THAI-SER, chốt 29/11 trước khi chạy hay phân tích seed 1, 2 (chỉ đã có seed 42):**
- Hệ thống, trên tập test của cách chia "Cách chia, chốt 29/11", UA gộp: cross = trung bình xác suất ExHuBERT seed s + wav2vec2-base (EN) seed s, s ∈ {42, 1, 2}; same_EN = EN seed s + EN seed t (s < t, 3 cặp); same_B1 = ExHuBERT seed s + seed t (3 cặp); mỗi hệ thống lấy trung bình UA qua các cặp của nó.
- **Đại lượng chính:** D_TH = cross − same_M, với M là encoder có UA gộp trung bình 3 seed cao hơn (ExHuBERT hoặc EN; chọn theo UA trung bình, ghi rõ). Báo thêm cross − same của encoder còn lại.
- **Độ bất định:** bootstrap theo người nói (1.000 lần, `np.unique`, `default_rng(0)`, mọi hệ thống tính trên cùng mẫu), KTC 95%.
- **Kết luận:** viết "ghép khác encoder hơn ghép hai lần chạy của encoder mạnh hơn" chỉ khi D_TH > 0 **và** KTC 95% trên toàn bộ tập test nằm trên 0; trường hợp khác viết "không phân biệt được". Phần kịch bản và phần ứng tác chỉ mô tả.
- Δ theo quy tắc cũ (so với model tốt hơn trong cặp) vẫn được tính và báo như đã chốt, kèm ghi chú về độ lệch của mốc đó (xem mục "Phát hiện sau review Draft 5").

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
