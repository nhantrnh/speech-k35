# THAI-SER: lộ nội dung (câu kịch bản, tình huống ứng tác)

**Đính chính (29/11):** bản trước của file này dùng mã trong tên file (`scriptN_t_E…`) làm "câu kịch bản"; chữ số `E` là ô cảm xúc được giao, nên baseline đã đọc nhãn từ tên file và kết luận sai rằng phần kịch bản lộ nội dung. Bản này thay hoàn toàn bảng cũ: nội dung lấy từ metadata chữ của dataset (`script_sent`, `situation_desc`), không dùng mã trong tên file.

Nguồn: [43_thaiser_leakage.py](../scripts/43_thaiser_leakage.py). Kịch bản: 3796 câu, 3 câu thoại, câu thoại nào cũng được đọc với đủ 4 cảm xúc. Ứng tác: 4579 câu, 15 tình huống, 30 vai; tỉ lệ câu của cảm xúc phổ biến nhất trong một vai: trung vị 0,933, nhỏ nhất 0,667.

## 8 fold của paper (chia theo session)

| Hệ thống | Loại câu test | Số câu test | UA gộp | UA (TB các fold) | SD | Số fold | Tỉ lệ câu test có nội dung đã gặp trong train |
|---|---|---|---|---|---|---|---|
| không nghe âm thanh: nhãn đa số theo câu thoại (script_sent) | script | 1857 | 0,250 | 0,250 | 0,000 | 8 | 1,000 |
| không nghe âm thanh: nhãn đa số theo tình huống | impro | 2283 | 0,770 | 0,740 | 0,085 | 8 | 1,000 |
| không nghe âm thanh: nhãn đa số theo vai (situation_desc) | impro | 2283 | 0,935 | 0,919 | 0,017 | 8 | 1,000 |
| probe exhubert | script | 1857 | 0,894 | 0,889 | 0,030 | 8 |  |
| probe exhubert | impro | 2283 | 0,808 | 0,793 | 0,061 | 8 |  |
| probe exhubert, train và test chỉ ứng tác | impro | 2283 | 0,806 | 0,791 | 0,046 | 8 |  |
| probe w2v2_en | script | 1857 | 0,839 | 0,839 | 0,047 | 8 |  |
| probe w2v2_en | impro | 2283 | 0,790 | 0,771 | 0,065 | 8 |  |
| probe w2v2_en, train và test chỉ ứng tác | impro | 2283 | 0,783 | 0,763 | 0,069 | 8 |  |

## Cách chia mới: session tách, tình huống ứng tác tách (5 fold, folds_thaiser_cross.csv)

Fold của [44_thaiser_cross_folds.py](../scripts/44_thaiser_cross_folds.py) (paper/PLAN_C.md, "Cách chia, chốt 29/11 … chỉ tách nội dung cho phần ứng tác"). Test fold k: session thuộc nhóm k và (câu kịch bản hoặc tình huống thuộc phần k); train: session khác nhóm k và (câu kịch bản hoặc tình huống khác phần k). Hợp 5 tập test: 4735 câu.

| Hệ thống | Loại câu test | Số câu test | UA gộp | UA (TB các fold) | SD | Số fold | Tỉ lệ câu test có nội dung đã gặp trong train |
|---|---|---|---|---|---|---|---|
| không nghe âm thanh: nhãn đa số theo câu thoại (script_sent) | script | 3796 | 0,250 | 0,250 | 0,000 | 5 | 1,000 |
| không nghe âm thanh: nhãn đa số theo tình huống | impro | 939 | 0,250 | 0,267 | 0,037 | 5 | 0,000 |
| không nghe âm thanh: nhãn đa số theo vai (situation_desc) | impro | 939 | 0,250 | 0,267 | 0,037 | 5 | 0,000 |
| probe exhubert | script | 3796 | 0,891 | 0,890 | 0,008 | 5 |  |
| probe exhubert | impro | 939 | 0,750 | 0,824 | 0,061 | 5 |  |
| probe exhubert, train và test chỉ ứng tác | impro | 939 | 0,762 | 0,797 | 0,093 | 5 |  |
| probe w2v2_en | script | 3796 | 0,855 | 0,853 | 0,023 | 5 |  |
| probe w2v2_en | impro | 939 | 0,698 | 0,778 | 0,067 | 5 |  |
| probe w2v2_en, train và test chỉ ứng tác | impro | 939 | 0,650 | 0,750 | 0,097 | 5 |  |
