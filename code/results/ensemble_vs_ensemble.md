# ViSEC 5 seed: so bản ghép với bản ghép cùng cỡ (hậu kiểm)

Nguồn: [49_ensemble_vs_ensemble.py](../scripts/49_ensemble_vs_ensemble.py). Lý do và định nghĩa: docstring. Mốc "model tốt hơn trong cặp" của Δ chốt trước (47) ưu ái ghép khác encoder; ở đây mọi hệ thống đều là trung bình xác suất của 2 model.

| Góc nhìn | cross − same_vi [KTC 95%] | cross_diff − same_vi [KTC 95%] | cross − single_vi [KTC 95%] | same_vi − single_vi [KTC 95%] |
|---|---|---|---|---|
| toàn bộ | +0,0035 [−0,0043; +0,0205] | +0,0052 [−0,0027; +0,0223] | +0,0127 [+0,0049; +0,0289] | +0,0092 [+0,0067; +0,0118] |
| bỏ speaker 0 | +0,0099 [−0,0014; +0,0224] | +0,0120 [+0,0004; +0,0247] | +0,0191 [+0,0084; +0,0309] | +0,0092 [+0,0056; +0,0128] |
| fold 0, 2, 3, 4 | +0,0047 [−0,0013; +0,0204] | +0,0063 [+0,0001; +0,0225] | +0,0137 [+0,0074; +0,0290] | +0,0090 [+0,0060; +0,0119] |

UA gộp trung bình (toàn bộ): cross 0,6088, cross_diff 0,6105, same_vi 0,6053, same_ex 0,5824, single_vi 0,5962
