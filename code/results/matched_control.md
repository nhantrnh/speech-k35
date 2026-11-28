# Đối chứng ngang hàng cho ensemble cùng encoder (hậu kiểm)

Nguồn: [35_matched_control.py](../scripts/35_matched_control.py). Mức tăng = UA gộp của trung bình xác suất − UA gộp của thành phần tốt hơn, trên cùng tập câu của góc nhìn. 3 seed (42, 1, 2), gộp frame đã sửa. Chỉ có ước lượng điểm.

| Kiểu ghép | Số cặp | toàn bộ: TB [min; max] | bỏ speaker 0: TB [min; max] | fold 0, 2, 3, 4: TB [min; max] |
|---|---|---|---|---|
| cùng ExHuBERT, khác seed | 3 | +0,002 [−0,002; +0,004] | +0,002 [+0,001; +0,003] | +0,002 [−0,002; +0,005] |
| cùng wav2vec2-vi, khác seed | 3 | −0,002 [−0,013; +0,008] | +0,005 [−0,003; +0,011] | −0,003 [−0,014; +0,007] |
| cùng wav2vec2-en, khác seed | 3 | +0,012 [+0,006; +0,015] | +0,006 [+0,003; +0,011] | +0,009 [+0,003; +0,014] |
| ExHuBERT + wav2vec2-vi, cùng seed | 3 | +0,014 [+0,003; +0,022] | +0,020 [+0,016; +0,024] | +0,015 [+0,005; +0,023] |
| ExHuBERT + wav2vec2-vi, khác seed | 6 | +0,014 [+0,002; +0,028] | +0,020 [+0,012; +0,031] | +0,015 [+0,001; +0,027] |
| ExHuBERT + wav2vec2-en, cùng seed | 3 | +0,012 [+0,012; +0,012] | +0,024 [+0,018; +0,030] | +0,007 [+0,005; +0,010] |
| ExHuBERT + wav2vec2-en, khác seed | 6 | +0,010 [+0,001; +0,024] | +0,021 [+0,016; +0,025] | +0,005 [−0,006; +0,019] |
| wav2vec2-vi + wav2vec2-en, cùng seed | 3 | −0,006 [−0,016; +0,000] | +0,012 [+0,002; +0,018] | −0,011 [−0,021; −0,003] |
| wav2vec2-vi + wav2vec2-en, khác seed | 6 | −0,005 [−0,016; +0,008] | +0,010 [+0,003; +0,022] | −0,010 [−0,023; +0,005] |

- *Cùng seed*: hai thành phần train trên cùng tập người nói (validation chọn bằng cùng seed). *Khác seed*: tập train khác nhau, ngang hàng với ghép cùng encoder khác seed.

## 2. Sửa phần đệm: chênh UA gộp theo nhóm độ dài câu

Câu dài hơn 3 giây không bị đệm, nên chênh lệch ở nhóm này chỉ phản ánh nhiễu do train lại.

| So sánh | Nhóm độ dài | Số câu | Seed 42 / 1 / 2 |
|---|---|---|---|
| ExHuBERT (mask − không mask) | ≤ 1,5 giây | 1577 | +0,011 / −0,000 / +0,038 |
| ExHuBERT (mask − không mask) | 1,5–3 giây | 2891 | +0,003 / +0,016 / +0,006 |
| ExHuBERT (mask − không mask) | > 3 giây | 812 | −0,015 / +0,018 / +0,006 |
| wav2vec2-vi (không đệm − đệm) | ≤ 1,5 giây | 1577 | +0,020 / +0,019 / −0,001 |
| wav2vec2-vi (không đệm − đệm) | 1,5–3 giây | 2891 | +0,013 / −0,005 / −0,017 |
| wav2vec2-vi (không đệm − đệm) | > 3 giây | 812 | +0,021 / +0,009 / −0,001 |
