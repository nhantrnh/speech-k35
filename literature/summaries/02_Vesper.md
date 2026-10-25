# Vesper: PTM nhỏ gọn chuyên cho SER (IEEE TAC 2024, Q1)
- **Paper:** *Vesper: A Compact and Effective Pretrained Model for Speech Emotion Recognition*, Weidong Chen et al. (Xiaofen Xing, Peihao Chen, Xiangmin Xu; South China University of Technology). arXiv: https://arxiv.org/abs/2307.10757. Code và checkpoint: https://github.com/HappyColor/Vesper
- **Một câu tóm tắt:** Lấy một số layer của WavLM Large để làm model nhỏ hơn, rồi pretrain tiếp không cần nhãn trên dữ liệu cảm xúc. Quá trình này dùng masking theo năng lượng tín hiệu và có giám sát phân tầng lẫn chéo tầng từ WavLM Large. Kết quả là Vesper-4 (4 layer) vượt WavLM Base (12 layer), còn Vesper-12 ngang hoặc vượt WavLM Large (24 layer).

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp
**Bài toán.** Các pretrained model (PTM) lớn cho tiếng nói như wav2vec 2.0, HuBERT, WavLM được huấn luyện cho mục đích chung (task-agnostic). Vì vậy chúng chưa tối ưu cho SER và quá nặng để triển khai thực tế (tr. 1).

**Research gap.** Hai hướng hiện có đều không giải quyết trọn vẹn. Knowledge distillation làm model nhỏ hơn nhưng model học trò vẫn task-agnostic. Fine-tune bằng dữ liệu có nhãn thì tốn nhãn mà kích thước model vẫn giữ nguyên (tr. 1–2).

**Giải pháp.** Tác giả đề xuất một quy trình gồm hai bước: nén ngay lúc khởi tạo, rồi pretrain tiếp có tính đến đặc thù của tác vụ mà không cần nhãn (Fig. 2, tr. 3). Áp dụng cho SER, họ thu được Vesper với ba thành phần: emotion-guided masking dựa trên năng lượng RMS, hierarchical self-supervision và cross-layer self-supervision (tr. 4–6).

## 2. Deep dive
### 2.1 Research gap
- PTM hiện nay được pretrain theo kiểu task-agnostic nên "luôn còn chỗ để cải thiện" trên từng tác vụ cụ thể. Ngoài ra chúng tốn nhiều tài nguyên tính toán và lưu trữ (tr. 1).
- Knowledge distillation (như DistilBERT) nén được model, nhưng "không đưa đặc trưng của tác vụ vào". Model học trò vẫn task-agnostic, dẫn tới lệch giữa mục tiêu pretrain và tác vụ downstream (tr. 1–2, tr. 3).
- Fine-tune PTM trực tiếp cần dữ liệu có nhãn, thứ vốn khó thu thập và tốn kém. Kích thước model cũng không giảm (tr. 2).
- Khi dùng PTM như feature extractor, hệ thống tổng thể vẫn lớn. Một classifier đơn giản có thể không ánh xạ tốt biểu diễn chung sang không gian của tác vụ, còn downstream model thì phải thiết kế và tinh chỉnh thủ công nhiều (tr. 3).

### 2.2 Giải pháp
1. **Nén lúc khởi tạo (tr. 4).** Vesper giữ nguyên kiến trúc WavLM Large, chỉ giảm số Transformer layer từ M=24 xuống N. Layer thứ i của Vesper được chép từ layer thứ (1+⌊M/N⌋×(i−1)) của WavLM Large (uniform extraction). Tác giả có thử thêm hai cách khác là trung bình đều các khối layer và distillation bằng KL. CNN encoder được chép nguyên và đóng băng trong suốt quá trình.
2. **Emotion-guided masking (tr. 4–5).**
   - Tính năng lượng RMS theo từng frame (Eq. 2), chuẩn hoá về [0,1], rồi chia thành ba vùng: năng lượng cao (0.5, 1], năng lượng thấp (0.2, 0.5] và nhiễu [0, 0.2].
   - Một nửa số tâm mask được chọn ngẫu nhiên trong vùng năng lượng cao, nửa còn lại trong vùng năng lượng thấp. Vùng nhiễu không bao giờ bị mask.
   - Mask mức âm vị có độ dài 160 ms, đặt ở đầu vào layer 1, với 20 vị trí. Mask mức từ có độ dài 800 ms, đặt ở layer giữa (N/2), với 4 vị trí lấy lại từ các tâm của mask âm vị (tr. 5, tr. 7). Hai độ dài này dựa trên thống kê thời lượng âm vị và từ trong SpeechFormer++.
3. **Hierarchical self-supervision (tr. 5–6).** WavLM Large được đóng băng và đóng vai teacher. Ở các vị trí bị mask, output của layer N/2 trong Vesper phải dự đoán output layer 12 của WavLM (L_l), còn output layer N phải dự đoán layer 24 (L_h). Cả hai dùng loss MSE, kèm predictor gồm 2 lớp linear (Eq. 10–11). Lý do: các layer nông mang thông tin âm học, layer sâu mang thông tin ngữ nghĩa.
4. **Cross-layer self-supervision (tr. 6).** Output layer cuối của Vesper còn phải dự đoán output layer 12 của WavLM trên **mọi** vị trí, không chỉ vùng bị mask (L_x, Eq. 12). Mục đích là để layer cuối giữ cả thông tin âm học lẫn ngữ nghĩa.
5. **Loss tổng (tr. 6–7).** L = λ_l·L_l + λ_h·L_h + λ_x·L_x, với λ = 1.0 / 0.1 / 1.0.
6. **Thiết lập huấn luyện (Bảng I, tr. 7).**
   - Pretrain: 100 epoch, AdamW, learning rate 5e-4, batch 32, audio cắt về 5 s.
   - Đánh giá downstream: Vesper **đóng băng**, chỉ train classifier (2 lớp FC với average pooling ở giữa, hidden 256), dùng tổng có trọng số các layer theo chuẩn SUPERB. Train 50 epoch bằng SGD (tr. 7).
   - Phần cứng: một GPU RTX 2080 Ti (tr. 7).

## 3. Kết quả
- **Dữ liệu (tr. 6):**
  - Pretrain trên LSSED (tiếng Anh): 820 người nói, 147,025 mẫu, khoảng 206 giờ, không dùng nhãn.
  - IEMOCAP (tiếng Anh): 5,531 câu, 4 lớp, gộp excited vào happy.
  - MELD (tiếng Anh, lấy từ phim Friends): 13,708 câu, 7 lớp.
  - CREMA-D (tiếng Anh): 7,442 clip, 91 diễn viên, 6 lớp.
- **Metric (tr. 6):**
  - WA: accuracy trọng số theo số mẫu, tức accuracy tổng.
  - UA: trung bình recall theo từng lớp.
  - WF1: F1 trung bình có trọng số.
  - Metric chính là WA cho IEMOCAP và CREMA-D, WF1 cho MELD (vì mất cân bằng lớp).
- **Protocol so sánh:**
  - IEMOCAP: 5-fold cross-validation speaker-independent (theo session).
  - MELD: dùng split chính thức, chọn model theo tập validation.
  - CREMA-D: chia 80/20. Bài **không nói rõ** split này có speaker-independent hay không (tr. 6).
  - Baseline chính là WavLM Base và WavLM Large, cùng dùng classifier SUPERB. Ngoài ra có so với hai downstream mạnh hơn là Shiftformer và SpeechFormer (Bảng IV), so với các hệ thống SER đã công bố (Bảng V) và thử thay WavLM bằng HuBERT (Bảng XII).

**Bảng số chính (classifier SUPERB, upstream đóng băng)**

| Dataset | Model | #Params | WA | UA | WF1 | Nguồn |
|---|---|---|---|---|---|---|
| IEMOCAP | WavLM Base | 94.70M | 0.659† | – | – | Bảng II–III, tr. 7 |
| IEMOCAP | Vesper-4 | 63.52M | 0.684 | 0.693 | 0.683 | Bảng III, tr. 7 |
| IEMOCAP | WavLM Large | 316.62M | 0.706† | – | – | Bảng III, tr. 7 |
| IEMOCAP | Vesper-12 | 164.29M | 0.707 | 0.708 | 0.706 | Bảng III, tr. 7 |
| MELD | WavLM Large / Vesper-12 | | 0.542 / 0.535 | 0.253 / 0.268 | 0.476 / 0.480 | Bảng III, tr. 7 |
| CREMA-D | WavLM Base / Vesper-4 | | 0.599 / 0.734 | 0.599 / 0.737 | 0.600 / 0.733 | Bảng III, tr. 7 |
| CREMA-D | WavLM Large / Vesper-12 | | 0.757 / 0.772 | 0.762 / 0.776 | 0.755 / 0.768 | Bảng III, tr. 7 |
| IEMOCAP | Vesper-12 + Shiftformer | | 0.737 | 0.743 | 0.735 | Bảng IV–V, tr. 8 |

† Số lấy từ paper WavLM gốc, không phải do tác giả tự chạy lại (tr. 7).

Về chi phí tính toán, FLOPs giảm 22.1% (Vesper-4 so với WavLM Base) và 41.9% (Vesper-12 so với WavLM Large) (tr. 7).

**Cái gì work, cái gì không, vì sao**

*Tác giả khẳng định:*
- **Khởi tạo:** Uniform extraction tốt nhất trong mọi trường hợp, hơn cả distillation. Ví dụ với Vesper-4 trên IEMOCAP, WA là 0.684 với extraction so với 0.665 với distillation. Khởi tạo ngẫu nhiên tệ nhất (0.534) (Bảng VI, tr. 9). Như vậy tri thức có sẵn trong WavLM là yếu tố then chốt.
- **Masking:** Emotion-guided masking hơn random masking 1–2.8% WA. Riêng MELD với Vesper-4 thì WA giảm nhẹ (0.501 so với 0.506), nhưng WF1 tăng (Bảng VII, tr. 9).
- **Các loss:**
  - Bỏ L_l: Vesper-4 giảm 2.3% WA trên IEMOCAP.
  - Chỉ dùng L_h: kém nhất, giảm 1.0–3.7%.
  - Bỏ L_x: Vesper-4 trên IEMOCAP còn 0.668 WA (Bảng VIII, tr. 9–10).
- **Thêm pitch vào tiêu chí masking:** chỉ tăng thêm 0.1–0.5% (Bảng IX, tr. 10).
- **Thêm target từ nhiều layer hơn (6, 18):** không cải thiện ổn định, thậm chí giảm với Vesper-12. Tác giả cho rằng giám sát quá nhiều làm Vesper "giống WavLM" hơn (Bảng X, tr. 10).
- **Chỉ dùng layer cuối:** Vesper gần như không mất gì (−0.3% đến +0.4% WA trên IEMOCAP), trong khi WavLM Base mất 10.2% WA. Nhờ L_x, chỉ cần layer cuối là đủ (Bảng XI, tr. 11).
- **Thay WavLM bằng HuBERT:** quy trình vẫn hiệu quả, ví dụ Vesper-12 đạt 0.688 so với 0.676 của HuBERT Large trên IEMOCAP (Bảng XII, tr. 12).
- **t-SNE:** happy và angry vẫn lẫn vào nhau với Vesper-4 (tr. 11–12).

*Nhận xét của người đọc:*
- Phần lớn mức tăng có thể đến từ việc **pretrain tiếp trên dữ liệu cảm xúc trong miền** (LSSED, 206 giờ) chứ không hẳn từ các thủ thuật masking. Bài thiếu một baseline "WavLM Large pretrain tiếp trên LSSED với random mask, không nén" để tách bạch hai yếu tố này.
- Các ablation chênh nhau khoảng 1–2%, chạy một lần, không báo phương sai. Trên MELD, nhiều thay đổi nằm trong phạm vi nhiễu.
- Trên CREMA-D (người nói đọc theo kịch bản cố định), mức tăng lớn so với WavLM Base có thể phần nào phản ánh khác biệt về protocol.

## 4. Ưu điểm / Nhược điểm
**Ưu điểm**
- Ý tưởng đơn giản, dễ cài đặt: chép layer, tính mask theo năng lượng, dùng MSE với teacher đóng băng. Không cần nhãn.
- Model nhỏ hơn 33–48% về tham số mà hiệu năng bằng hoặc tốt hơn (tr. 7).
- Ablation đầy đủ cho từng thành phần, có kiểm tra tính tổng quát với HuBERT.
- Công bố cả code lẫn checkpoint (tr. 2). Chỉ dùng layer cuối là đủ, nên dễ đem đi dùng làm feature extractor.

**Nhược điểm**
- Chỉ đánh giá trên tiếng Anh, pretrain cũng trên tiếng Anh (LSSED). Không có thí nghiệm đa ngôn ngữ hay cross-corpus (nhận xét của người đọc).
- Số liệu của WavLM trên IEMOCAP lấy từ paper gốc, không tự chạy lại, nên so sánh có thể chưa hoàn toàn cùng điều kiện (tác giả tự ghi chú nguồn ở tr. 7; đánh giá này là nhận xét của người đọc).
- Thêm target từ nhiều layer hơn lại làm giảm hiệu năng, và lý do chỉ dừng ở giả thuyết (tác giả tự nêu, tr. 10).
- Happy và angry vẫn khó tách (tác giả tự nêu, tr. 12).
- Chạy một lần, không có độ lệch chuẩn hay kiểm định thống kê. Mức tăng của nhiều ablation nhỏ (nhận xét của người đọc).
- Giả định "năng lượng cao hoặc thấp thì nhiều cảm xúc" khá thô. Masking chỉ chọn vị trí theo năng lượng, không dùng đến nhãn cảm xúc (nhận xét của người đọc).
- Pretrain vẫn cần chạy WavLM Large forward làm teacher trên 206 giờ audio, tốn tài nguyên. Bài không báo thời gian pretrain (nhận xét của người đọc).

## 5. Take-away
- Có thể "chuyên môn hoá" một PTM chung cho SER mà không cần nhãn: pretrain tiếp trên audio giàu cảm xúc, dùng chính model lớn làm teacher.
- Khởi tạo bằng cách chép layer đều đặn từ model lớn vừa đơn giản vừa tốt hơn distillation (Bảng VI).
- Thông tin cảm xúc phân bố ở nhiều layer. Classifier ăn vào layer cuối của WavLM thì mất nhiều điểm, nên cần kết hợp nhiều layer (weighted sum) hoặc ép layer cuối chứa cả thông tin âm học (L_x). Điều này khớp với kết quả của nhóm: trung bình 8 layer cho UA cao hơn.
- Prosody (năng lượng, pitch) có thể dùng làm tín hiệu "prior" rẻ để hướng quá trình self-supervised vào vùng nhiều cảm xúc.
- Cách đánh giá chuẩn của bài là upstream đóng băng cộng với classifier nhỏ. Đây chính là thiết lập của nhóm, nên số liệu có thể so sánh về mặt phương pháp.

## 6. Future work
- **Tác giả đề xuất:** áp dụng cùng quy trình cho các tác vụ khác như speaker recognition và speech enhancement, thiết kế lại mục tiêu pretrain theo đặc thù từng tác vụ (tr. 12). Họ cũng gợi ý thêm các đặc trưng liên quan cảm xúc (như pitch) vào masking để cải thiện thêm (tr. 10).
- **Open problems người đọc thấy:**
  1. Emotion-specific pretraining có chuyển được sang ngôn ngữ khác, đặc biệt ngôn ngữ có thanh điệu, không? Ở tiếng Việt, pitch mang nghĩa từ vựng nên tiêu chí masking theo pitch có thể không còn là "emotion-guided".
  2. Hiệu quả ra sao khi dùng audio không nhãn trong miền với ít giờ dữ liệu (vài chục giờ) và ít tài nguyên tính toán?
  3. So sánh công bằng với các model emotion-specific mới hơn như emotion2vec trên cùng protocol speaker-independent.

## 7. Liên hệ với đồ án của nhóm
**(a) Có chạy hoặc tái sử dụng được trên ViSEC không?**
- **Dùng ngay (khả thi trên CPU):** Tải checkpoint Vesper-12 (164M tham số) hoặc Vesper-4 (63.5M) từ repo, dùng làm feature extractor đóng băng. Có thể lấy layer cuối hoặc trung bình các layer, mean-pool theo thời gian, rồi cho qua logistic regression với đúng 5-fold speaker-independent CV hiện tại. ViSEC chỉ có 3.18 giờ nên trích đặc trưng một lần trên CPU là làm được. Vesper-4 nhẹ hơn cả WavLM Base (Bảng II).
- **Thí nghiệm nên làm:** So sánh Vesper-12 với emotion2vec+base (cùng trung bình layer). Bảng XI cho thấy layer cuối của Vesper gần như bằng weighted sum, nên kiểm tra xem trên tiếng Việt điều này còn đúng không. Lưu ý Vesper chỉ pretrain trên tiếng Anh, nên khả năng chuyển sang tiếng Việt là câu hỏi thực nghiệm.
- **Pretrain lại kiểu Vesper:** Cần chạy WavLM Large teacher cùng student trên GPU. Paper làm 100 epoch trên 206 giờ với RTX 2080 Ti (tr. 6–7). Trên Colab miễn phí chỉ khả thi ở quy mô rất nhỏ: Vesper-4, vài chục giờ audio tiếng Việt không nhãn, ít epoch. Không nên pretrain trên chính 3.18 giờ ViSEC (rủi ro overfit hoặc rò rỉ thông tin), nếu có làm thì chỉ dùng tập train của từng fold.

**(b) Ý tưởng có thể thành đóng góp cho SER tiếng Việt**
- **Kiểm chứng masking theo prosody trên ngôn ngữ thanh điệu:** So sánh mask theo energy, energy + pitch và random khi pretrain tiếp một model nhỏ trên audio tiếng Việt. Giả thuyết là pitch ít hữu ích hơn trong tiếng Việt vì nó bị lẫn với thanh điệu. Đây là một phát hiện có ý nghĩa nếu kiểm chứng được.
- **Ý tưởng cross-layer áp dụng nhẹ, không cần pretrain:** Việc trung bình 8 layer của emotion2vec đã cho UA tăng từ khoảng 50% lên khoảng 53%. Nhóm có thể thử học trọng số theo layer (weighted sum như SUPERB) hoặc ghép (concat) layer nông với layer sâu, đúng với tinh thần "âm học và ngữ nghĩa bổ sung cho nhau" của bài.
- **Pooling theo năng lượng:** Dùng vùng năng lượng cao hoặc thấp (ngưỡng 0.2/0.5) để làm pooling có trọng số hoặc bỏ frame nhiễu trước khi mean-pool. Cách này rẻ, chạy được trên CPU và dễ đánh giá.

## 8. Ghi chú độ tin cậy
- **Bảng VII và VIII bị dính dòng khi trích text.** Ở Bảng VIII, các dấu √ bị gộp nên không đọc trực tiếp được từng dòng ứng với tổ hợp loss nào. Tôi gán theo cách đối chiếu với số trong phần text: dòng 1 là chỉ L_h, dòng 2 là L_l + L_h (không L_x), dòng 3 là L_h + L_x (không L_l), và khớp được với IEMOCAP và CREMA-D của Vesper-4. Các ô còn lại chưa kiểm chứng riêng.
- Bảng XI có ký tự lạ ở ô "‘0.737" (CREMA-D, Vesper-4). Tôi đọc là 0.737, khớp với Bảng III.
- Bài không nêu rõ split 80/20 của CREMA-D có speaker-independent hay không.
- Bài không nêu thời gian pretrain hay tổng chi phí GPU.
- Có checkpoint công khai hay không: dựa trên câu "code and the pretrained Vesper are publicly available" (tr. 2). Chưa kiểm tra repo thực tế.
- Phần reference không được đọc chi tiết, vì chỉ là danh mục tài liệu tham khảo.
