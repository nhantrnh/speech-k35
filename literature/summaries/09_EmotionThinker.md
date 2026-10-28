# EmotionThinker: SER dạng suy luận bằng RL, có tăng cường prosody (ICLR 2026 oral, A*)

- **Paper:** *EmotionThinker: Prosody-Aware Reinforcement Learning for Explainable Speech Emotion Reasoning*. Dingdong Wang et al. (CUHK + Microsoft). arXiv: https://arxiv.org/abs/2601.15668. Code: https://github.com/dingdongwang/EmotionThinker (model khoảng 17,9 GB trên Hugging Face).
- **Một câu tóm tắt:** Bài báo fine-tune Qwen2.5-Omni-7B để tăng khả năng cảm nhận prosody, rồi huấn luyện RL (GRPO cộng thêm reward cho chất lượng suy luận). Mô hình thu được vừa dự đoán cảm xúc vừa sinh lời giải thích dựa trên pitch, energy, tốc độ nói, ngữ điệu và trọng âm. Kết quả vượt 16 SpeechLLM mã nguồn mở.

## 1. Tóm tắt: Bài toán → Research gap → Giải pháp

**Bài toán.** Các SpeechLLM hiện vẫn coi SER là phân loại nhãn rời rạc nên không giải thích được vì sao chọn nhãn đó. Khả năng suy luận của LLM vì vậy bị bỏ phí (tr. 1).

**Gap.** Tác giả nêu ba vấn đề (tr. 2). Thứ nhất, chưa có dữ liệu có chú thích âm học chi tiết để làm supervision cho suy luận. Thứ hai, SpeechLLM cảm nhận prosody (stress, intonation, pitch) yếu. Thứ ba, reward dựa trên luật (chỉ chấm đáp án đúng/sai) không giám sát được chất lượng suy luận, dẫn tới reward hacking: đáp án đúng nhưng lý lẽ sai.

**Giải pháp.** Gồm ba giai đoạn (tr. 3). (1) Xây bộ EmotionCoT-35K gồm các chuỗi chain-of-thought do GPT-4o sinh từ đặc trưng prosody trích tự động. (2) Prosody-centric SFT để tạo EmotionThinker-Base. (3) Huấn luyện RL bằng GRPO-PTR, trong đó reward suy luận được đưa vào dần dần và có trọng số "độ tin cậy".

## 2. Deep dive

### 2.1 Research gap
- SpeechLLM cho cảm xúc chia thành ba nhóm: general-purpose, empathetic dialogue và emotion captioning. Theo tác giả, cả ba nhóm chủ yếu tối ưu độ chính xác phân loại. Nhóm captioning chỉ mô tả bề mặt, "thiếu liên kết nhân quả" giữa đặc trưng âm học và cảm xúc (tr. 3).
- RL kiểu DeepSeek-R1 đã thành công với VLM nhưng "largely underexplored" trong speech. Reward chỉ dựa trên outcome không bảo đảm mô hình nắm đúng các tín hiệu prosody trong quá trình suy luận (tr. 3).
- **Bằng chứng SpeechLLM yếu prosody** (tr. 4, 8–9, Bảng 5). Tác giả lấy 1.000 utterance chưa thấy khi huấn luyện từ bộ dữ liệu prosody-centric và hỏi mô hình mức pitch/speed/energy, kiểu intonation và từ được nhấn. Metric là accuracy. Qwen2.5-Omni-7B chỉ đạt 25,71 (pitch), 29,94 (speed), 27,67 (energy), 25,83 (intonation) và 30,24% (stress). Đây là đánh giá kiểu hỏi-đáp trên đầu ra sinh văn bản, **không phải linear probe** trên embedding. Bài không ghi số lớp của từng thuộc tính nên không biết chance level.

### 2.2 Giải pháp
1. **EmotionCoT-35K** (tr. 4, 16–17). Gồm 35.000 cặp speech–reasoning, khoảng 200 giờ, 9 nhãn (Neutral, Happy, Sad, Angry, Contempt/Disgust, Confused, Whisper, Surprise, Fear). Nguồn là IEMOCAP, MELD, Expresso, MEAD và EARS. Pipeline chú thích tự động như sau:
   - pitch và energy tính bằng DSP trên frame ngắn;
   - speed lấy từ forced alignment ở mức âm vị;
   - stress dự đoán bằng WhiStress (Whisper đông cứng cộng một head);
   - intonation contour làm mượt bằng Savitzky–Golay rồi phân thành style expressive/flat và pattern rising/falling/rising–falling/falling–rising;
   - giới tính và tuổi dự đoán bằng bộ phân loại trên wav2vec2.0.
   
   Các thuộc tính này được ghép vào prompt cho GPT-4o sinh `<think>…</think><answer>…</answer>`. **Lưu ý: prompt có chứa nhãn thật** (`groundtruth_emotion`, Hình 5, tr. 18).
2. **Prosody-centric SFT → EmotionThinker-Base** (tr. 4–5, 17–18). Corpus khoảng 500 giờ, gồm bốn phần:
   - (i) Stress-17K;
   - (ii) hỏi-đáp phân loại mức pitch/energy/speed/intonation trên GigaSpeech;
   - (iii) augmentation so sánh: cùng một câu được đổi pitch/energy/speed rồi nối lại, mô hình phải đoán thứ tự (ví dụ low → high → medium);
   - (iv) 5.000 mẫu CoT để cold-start.
   
   Stage I huấn luyện full-parameter cả audio encoder, adapter và LLM, có trộn thêm 20% text-only và 20% ASR, chạy 1 epoch với lr 1e-5. Stage II dùng LoRA chỉ trên LLM, 2 epoch.
3. **GRPO-PTR** (tr. 5–6). Tổng reward là R = α_f·R_f + α_o·R_o + α_t·τ·R_t, trong đó:
   - R_f là reward đúng format (0/1).
   - R_o là reward đúng nhãn (0/1).
   - R_t do một reward model chấm. Reward model là Qwen2.5-Omni-3B fine-tune trên 101.400 bộ (q, r, g), chấm bốn tiêu chí FA/IQ/CC/FS, mỗi tiêu chí thang 1–5; sau đó chuẩn hoá và lấy tổng có trọng số. Dữ liệu huấn luyện gồm 20.000 trace "vàng" (điểm 5) cộng các biến thể do GPT-4o cố ý làm kém đi (tr. 19).
   - τ là trọng số độ tin cậy: τ = 1 nếu R_t trung bình của nhóm đáp án đúng ≥ nhóm sai, ngược lại τ = exp(hiệu số).
   - "Progressive" nghĩa là ban đầu chỉ dùng R_o + R_f, đến khi accuracy đạt khoảng 50% mới bật R_t.
   
   Siêu tham số: 3.000 step, KL 0,04, lr 1e-6, K = 8, trọng số 1,0/0,3/0,5 (tr. 7).

## 3. Kết quả

- **Dữ liệu:** RL dùng 30.000 mẫu của EmotionCoT-35K. Đánh giá trên test set của IEMOCAP và MELD, cùng RAVDESS và SAVEE ở chế độ zero-shot (tr. 6). Tất cả đều là tiếng Anh.
- **Metric:** SER đo bằng "unweighted accuracy" (tr. 7). Chất lượng suy luận do GPT-4o chấm 1–5 theo FA/IQ/CC/FS, có so với một lời giải thích tham chiếu (tr. 7, 26–27). Ngoài ra có human eval trên 100 output (20 mẫu cho mỗi mô hình), 4 người chấm (tr. 8).
- **Baseline:** 13 SpeechLLM/OmniLLM tổng quát và 3 SpeechLLM chuyên cảm xúc (tr. 7). **Bài không mô tả protocol speaker-independent hay cách chia split.** IEMOCAP và MELD vừa là nguồn train vừa là test, không có cross-validation theo session.

| Mô hình | IEMOCAP | MELD | RAVDESS | SAVEE | Avg | Reasoning avg |
|---|---|---|---|---|---|---|
| Qwen2.5-Omni-7B | 45,70 | 54,64 | 64,77 | 52,49 | 50,83 | 2,87 |
| Kimi-Audio | 57,72 | 59,13 | 61,07 | 55,21 | 58,83 | 2,72 |
| BLSP-Emo | 76,00 | 57,30 | 72,00 | 63,73 | 65,41 | 2,73 |
| **EmotionThinker** | **77,68** | **59,71** | 71,56 | **73,96** | **68,89** | **3,98** |

(Bảng 2, tr. 7)

| Ablation (Bảng 4, tr. 8) | SER Acc | ER |
|---|---|---|
| Qwen2.5-Omni-7B | 50,83 | 2,87 |
| EmotionThinker-Base | 52,63 | 3,41 |
| V1 SFT | 53,91 | 3,78 |
| V2 GRPO | 62,91 | 3,45 |
| V3 PTR, RM chưa train | 66,67 | 3,36 |
| V4 PTR, bỏ τ | 67,71 | 3,74 |
| V5 PTR, không progressive | 62,80 | 3,76 |
| V6 GRPO-PTR | 68,89 | 3,98 |

Prosody SFT nâng các con số trong Bảng 5 (tr. 9) lên 75,11 / 68,70 / 69,42 / 60,25 / 71,50%. Human eval trung bình: EmotionThinker 4,4, Qwen2.5-Omni 3,5 (Bảng 3, tr. 7).

**Cái gì work, cái gì không, vì sao**

Những điều tác giả khẳng định:
- Prosody SFT tăng mạnh khả năng cảm nhận prosody, nhưng chỉ tăng nhẹ accuracy SER: 50,83 → 52,63.
- RL tốt hơn hẳn SFT với cùng dữ liệu: 62,91 so với 53,91.
- Reward model đã train, τ và progressive scheduling đều có đóng góp. Trong đó, thiếu progressive scheduling làm SER giảm mạnh nhất, còn 62,80.
- Số mẫu K từ 4 đến 16 gần như không ảnh hưởng (Bảng 6).
- α_t = 1,0 làm kết quả giảm xuống 65,52, có lẽ do huấn luyện không ổn định (Bảng 7, tr. 9).

Nhận xét của người đọc:
- Phần lớn lợi ích về accuracy đến từ RL với outcome reward (+10 điểm), không phải từ prosody.
- Reward suy luận chủ yếu cải thiện điểm ER, mà điểm ER lại do chính GPT-4o chấm theo rubric gần giống rubric dùng để huấn luyện reward model. Nguy cơ đánh giá vòng tròn vì vậy khá cao.
- Riêng τ chỉ đóng góp khoảng 1,2 điểm accuracy, và không có độ lệch chuẩn qua nhiều seed.

## 4. Ưu điểm / Nhược điểm

**Ưu điểm**
- Là một trong những công trình đầu tiên đưa RL kiểu R1 vào SER, có reward cho quá trình suy luận và cơ chế chống reward hacking rõ ràng (τ).
- Có bằng chứng định lượng rằng backbone SpeechLLM nghe prosody kém, và một công thức SFT cụ thể để khắc phục.
- Pipeline chú thích prosody tự động có thể tái dùng. Đánh giá trên 4 benchmark với 16 baseline, có ablation đầy đủ cho từng thành phần.
- Phát hành code và model.

**Nhược điểm**
- Bài không có mục Limitations. Tác giả chỉ thừa nhận đánh giá bằng GPT có thể bị bias và bổ sung human eval để giảm thiểu (tr. 8) (tác giả tự nêu).
- Chuỗi CoT được sinh khi GPT-4o đã biết nhãn thật, nên "suy luận" thực chất là hợp lý hoá ngược từ nhãn (nhận xét của người đọc).
- Không có protocol speaker-independent. IEMOCAP và MELD có mặt cả trong train lẫn test (nhận xét của người đọc).
- Thử nghiệm prosody là in-distribution: nhãn đến từ chính pipeline tự động, không báo chance level, và bài không kiểm tra độ chính xác của pipeline trên dữ liệu cảm xúc. Appendix nói pipeline "đáng tin cậy trên tiếng Anh và tiếng Trung" nhưng không đưa số (tr. 17) (nhận xét của người đọc).
- Human eval nhỏ (20 mẫu cho mỗi mô hình), không báo inter-rater agreement. Không chạy nhiều seed và không báo chi phí compute (nhận xét của người đọc).
- Phương pháp hoàn toàn dựa trên tiếng Anh: WhiStress, GPT-4o và các benchmark đều tiếng Anh (nhận xét của người đọc).

## 5. Take-away
- "SpeechLLM nghe prosody kém" là một giả thuyết đo được. Với Qwen2.5-Omni, độ chính xác chỉ khoảng 26–30% cho từng thuộc tính.
- Có thể dạy prosody bằng các tác vụ phụ rẻ: hỏi-đáp mức pitch/energy/speed và augmentation dạng so sánh thứ tự.
- Với SER, RL dùng outcome reward đơn giản đã tăng accuracy nhiều hơn SFT trên cùng dữ liệu.
- Khi thêm reward mềm (do mô hình chấm), cần cơ chế kiểm tra nó có khớp với outcome không (τ) và cần đưa vào dần dần.
- Avg trong Bảng 2 không phải trung bình cộng của 4 cột, nên khi so sánh với các bài khác phải kiểm tra lại cách tính.

## 6. Future work
- Tác giả không có mục future work riêng. Kết luận chỉ nói hướng tới "interpretable multimodal reasoning" (tr. 1, 9–10).
- Bài toán mở 1: đánh giá chất lượng suy luận độc lập với GPT-4o, ví dụ kiểm tra các khẳng định về prosody trong lời giải thích so với giá trị F0/energy đo thật.
- Bài toán mở 2: SER dạng suy luận cho ngôn ngữ có thanh điệu như tiếng Việt, nơi F0 vừa mang thanh điệu từ vựng vừa mang cảm xúc, và cho ngôn ngữ ít tài nguyên không có GPT-4o/WhiStress tương ứng.
- Bài toán mở 3: protocol speaker-independent và kiểm tra liệu CoT có thật sự nhân quả hay chỉ là hợp lý hoá.

## 7. Liên hệ với đồ án của nhóm

**(a) Có chạy hoặc tái dùng được trên ViSEC không?**

Không thể huấn luyện lại phương pháp:
- Cần full fine-tune một mô hình 7B trên khoảng 500 giờ dữ liệu, rồi 3.000 step GRPO với K = 8, cùng GPT-4o để sinh dữ liệu. Việc này vượt xa CPU và Colab free.
- Với suy luận zero-shot, checkpoint khoảng 17,9 GB không vừa GPU T4 16 GB ở fp16. Phải quantize 4-bit, mà trong bài không có hướng dẫn quantize (chưa kiểm chứng được là chạy ổn).
- Mô hình huấn luyện trên tiếng Anh với 9 nhãn. Nếu chạy được, chỉ nên dùng như một baseline zero-shot trên một tập con nhỏ của ViSEC, ánh xạ nhãn về 4 lớp. Khả năng nó đạt gần UA 50% là thấp, nhưng đây là suy đoán.

Phần tái dùng được trên CPU là **pipeline trích prosody**:
- tính mức pitch/energy/speed bằng DSP;
- làm mượt contour bằng Savitzky–Golay và gán nhãn rising/falling/flat.

Bỏ phần WhiStress vì chỉ hỗ trợ tiếng Anh.

**(b) Ý tưởng có thể thành đóng góp cho Vietnamese SER**
1. **Đo "prosody perception" của emotion2vec trên tiếng Việt.** Dùng pipeline trên để gán nhãn mức pitch/energy/speed/contour cho 5.280 câu ViSEC. Sau đó train linear probe trên từng layer trong 8 layer của emotion2vec+base. Mục tiêu là tìm layer nào mã hoá prosody, và đối chiếu với việc lấy trung bình 8 layer cho UA khoảng 53%. Việc này rẻ, chạy được trên CPU, và cho ra một phân tích mới vì tiếng Việt có thanh điệu.
2. **Ghép vector prosody tường minh** (vài chục chiều) với embedding emotion2vec rồi đưa vào logistic regression, đánh giá bằng 5-fold speaker-independent như hiện tại.
3. **Augmentation kiểu "comparative prosody"** (đổi pitch/speed/energy) làm auxiliary task, hoặc kiểm tra độ bền của mô hình. Cần cẩn thận với pitch shift vì có thể làm sai thanh điệu.

Vì một người nói chiếm 42% dữ liệu, nên chuẩn hoá prosody theo từng speaker (z-score F0 và energy) trước khi gán mức. Nếu không, nhãn "high pitch" sẽ chủ yếu phản ánh giới tính và người nói.

## 8. Ghi chú độ tin cậy
- Cột Avg của Bảng 2 không bằng trung bình cộng 4 cột. Ví dụ với EmotionThinker, trung bình cộng là khoảng 70,7, còn bảng ghi 68,89. Có thể đây là trung bình có trọng số theo số mẫu, nhưng bài không giải thích.
- Bảng 6 với K = 8 cho Avg 67,35, khác con số chính 68,89 dù K = 8 là cấu hình mặc định. Bài không giải thích chênh lệch này.
- Phần text gọi Bảng 6 là "Table 7" (tr. 9). Bảng 4 ghi V5 là "w-progressive" nhưng phần text gọi là "w/o-progressive"; tôi theo cách gọi trong text.
- Trong bản text trích xuất, chữ in đậm và gạch chân của Bảng 2 bị mất. Ô "57.3072.0063.73" của BLSP-Emo bị dính chữ; tôi tách thành 57,30 / 72,00 / 63,73. Cách tách này có vẻ đúng, nhưng chưa kiểm chứng được với PDF gốc.
- Bài không báo số lớp của từng thuộc tính prosody, kích thước test set của từng benchmark, phần cứng hay thời gian huấn luyện. Dung lượng 17,9 GB lấy từ đề bài, không có trong paper.
- **Bổ sung khi đọc lại (29/10/2026):**
  - **So sánh không cân bằng.** IEMOCAP và MELD có trong dữ liệu train của EmotionThinker (EmotionCoT-35K lấy từ hai bộ này, tr. 4), còn phần lớn baseline chạy zero-shot. Trên hai bộ zero-shot cho mọi model, EmotionThinker đạt 71,56 / 73,96, so với Qwen-Audio-Chat 70,11 / 71,53. Chênh chỉ khoảng 2 điểm, thay vì 12 điểm trên IEMOCAP.
  - Prompt sinh lập luận có chứa nhãn đúng `{item['emotion']}`, chỉ kèm dòng "Assume you do not know the ground-truth label" (Hình 2, tr. 3).
  - SFT ngữ điệu nâng khả năng nghe ngữ điệu từ khoảng 26% lên 75%, nhưng accuracy cảm xúc chỉ tăng 1,8 (50,83 → 52,63).
  - Phân tích chéo: `../analysis_top5.md` mục 2.2.
