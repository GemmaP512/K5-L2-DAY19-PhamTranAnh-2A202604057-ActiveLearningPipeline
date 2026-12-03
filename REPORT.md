# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), giữ nguyên cho cả ba vòng. Mỗi vòng train lại từ weight này trên toàn bộ ảnh đã gán đến vòng hiện tại, thay vì tiếp tục từ model của vòng trước.
- **Bộ test:** 30 ảnh, gồm 10 ảnh từ mỗi đoạn ghi R04, R05 và R06. Tổng cộng 94 box: 79 `car`, 6 `truck`, 9 `pedestrian`. Nhãn được chốt trước khi train, giữ nguyên qua các vòng; SHA-256: `ef32df31b2c6212d635817e3eca84c0feb6f57a8187d3618f297bc3e202f9324`.
- **Cách chọn 20 ảnh vòng 0:** dùng `python3 tools/al.py init --seed 42`, giữ nguyên danh sách công cụ sinh ra. Danh sách trải trên 7 đoạn ghi trong pool: R01, R02, R03, R07, R08, R09, R10; mỗi đoạn 2–3 ảnh. Cách chọn này tạo tập khởi đầu có nhiều đoạn ghi, tái lập được bằng seed và bảo đảm các ảnh trong cùng đoạn cách nhau ít nhất 3 giây. Đây là chọn theo quy tắc của công cụ, không phải chọn bằng điểm test hay bằng độ bất định của model.
- **Nhãn train:** vòng 0 có 20 ảnh/43 box (32 car, 7 truck, 4 pedestrian); vòng 1 bổ sung 15 ảnh/72 box (60 car, 9 truck, 3 pedestrian); vòng 2 bổ sung 15 ảnh/41 box (34 car, 1 truck, 6 pedestrian). Tổng cộng 50 ảnh khác nhau và 156 box: 126 car, 17 truck, 13 pedestrian. Không dùng ảnh test để train.
- **Quy ước gán nhãn:** áp dụng `docs/GUIDELINE.md` nhất quán cho test và train: mỗi vật một box ôm phần nhìn thấy, chiều cao tối thiểu 16 px trên ảnh gốc 480 × 300; không gán phản chiếu, xe buýt, xe máy, xe đạp hoặc rơ-moóc. Pickup thông thường thuộc `car`; pickup lắp thùng chuyên dụng cao hơn cabin thuộc `truck`. Không có quy ước bổ sung được ghi nhận ngoài guideline.
- **Cấu hình so sánh:** 50 epoch, ảnh 640, batch 8, `freeze=23`, AdamW, `lr0=0.001`, seed 19, `deterministic=True`. Các cấu hình này giữ nguyên giữa các vòng. Môi trường ghi trong kết quả: Ultralytics 8.4.215, PyTorch 2.14.1+cu130.

## 2. Kết quả từng phase

Bảng dưới lấy từ `results/summary.md`; số ảnh train là số ảnh tích lũy.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.721 | 0.796 | 0.830 | 0.812 | 0.876 | 0.366 | 0.920 |
| round0 | 20 | 0.775 | 0.828 | 0.819 | 0.824 | 0.915 | 0.499 | 0.911 |
| round1 | 35 | 0.876 | 0.853 | 0.862 | 0.857 | 0.914 | 0.778 | 0.936 |
| round2 | 50 | 0.821 | 0.814 | 0.883 | 0.847 | 0.921 | 0.637 | 0.904 |

AP50 được tính tại IoU 0,50; mAP50 là trung bình AP50 của ba lớp có nhãn test. Precision, recall và F1 trong bài được tính tại confidence 0,25. AP50 còn sử dụng các dự đoán dưới ngưỡng này, nên không thể suy trực tiếp AP50 từ số box hiện trong preview.

## 3. Từng vòng active learning

Giữ nguyên danh sách model chọn và đã duyệt hết ảnh ở cả hai vòng.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và giả thuyết |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 1 / 5 / 4 / 9 | `d19_086.jpg`: điểm bất định 0.9796, có 8 box dự đoán ở confidence từ 0.05 theo `results/round0/scores.csv`. Ảnh có xe ở nhiều khoảng cách, xe tập trung phía trái và vùng bóng râm. Giả thuyết: vật nhỏ, khoảng cách và tương phản khác nhau khiến một số box có confidence gần 0.5. |
| round2 | 15 / 15 | 36 / 1 / 0 / 4 / 3 | `d19_012.jpg`: điểm bất định 0.7354, có 5 box dự đoán ở confidence từ 0.05 theo `results/round1/scores.csv`. Ảnh có xe đỗ bên trái, cây che và ánh sáng chói xen bóng râm. Giả thuyết: các xe nhỏ hoặc bị che một phần làm model thiếu chắc chắn. |

Các thống kê chỉnh sửa lấy trực tiếp từ `labels/round1.edits.json` và `labels/round2.edits.json`. Cả hai vòng đều phải thêm 4 box bị thiếu; đồng thời xóa 9 box ở vòng 1 và 3 box ở vòng 2. Vì vậy, pre-label giúp giảm số khung cần vẽ từ đầu nhưng vẫn cần rà toàn ảnh để tìm vật bị bỏ sót và loại khung sai. Các nguyên nhân gây bất định nêu trên là giả thuyết từ ảnh; điểm uncertainty không tự chứng minh nguyên nhân của từng dự đoán.

## 4. Phân tích

### So sánh với baseline và giữa các vòng

Baseline có mAP50 0.721. Sau vòng 0, chỉ số tăng lên 0.775; vòng 1 đạt 0.876, cao nhất trong các vòng đã chạy. Vòng 2 đạt 0.821: vẫn cao hơn baseline khoảng 0.100 nhưng thấp hơn vòng 1 khoảng 0.056, tính từ số liệu chưa làm tròn trong `metrics.json`.

So với baseline, AP50 cuối cùng của `car` tăng từ 0.876 lên 0.921; `truck` tăng từ 0.366 lên 0.637; `pedestrian` giảm từ 0.920 xuống 0.904. `Truck` cải thiện nhiều nhất, khoảng 0.271, nhưng vẫn là lớp có AP50 thấp nhất ở vòng cuối. Số nhãn ít và mất cân bằng là một giới hạn đáng chú ý: test chỉ có 6 box truck, còn toàn bộ train có 17 box truck so với 126 box car. Đây là một giả thuyết giải thích độ dao động, chưa phải kết luận về quan hệ nhân quả.

Từ vòng 1 sang vòng 2, AP50 car tăng nhẹ từ 0.914 lên 0.921, trong khi truck giảm từ 0.778 xuống 0.637 và pedestrian giảm từ 0.936 xuống 0.904. Sự giảm ở truck đóng góp lớn nhất vào mức giảm mAP50. Vòng 2 chỉ bổ sung 1 box truck, nên thêm 15 ảnh không đồng nghĩa với bổ sung đủ ví dụ hữu ích cho lớp yếu này. Chất lượng nhãn, phân bố ảnh mới và dao động của phép train cũng có thể ảnh hưởng; thí nghiệm hiện tại chưa tách riêng các yếu tố đó.

Recall tổng tăng từ 0.862 ở vòng 1 lên 0.883 ở vòng 2, nhưng precision giảm từ 0.853 xuống 0.814 và F1 giảm từ 0.857 xuống 0.847. Ở confidence 0.25, vòng cuối có 83 TP, 19 FP và 11 FN. Riêng truck có 4 TP, 6 FP, 2 FN, precision 0.400 và recall 0.667. Model phát hiện được nhiều vật hơn về tổng thể, đồng thời tạo thêm nhận nhầm; vì vậy không thể kết luận vòng 2 tốt hơn chỉ dựa trên recall.

### Ví dụ lỗi theo ID ảnh

- **Bỏ sót — `d19_035.jpg`:** nhãn test có một `car` tại `(186, 150, 205, 166)`, cao đúng 16 px. Trong `results/round2/test_predictions.csv` không có dự đoán car ở confidence từ 0.25 khớp vật này tại IoU từ 0.5. Quan sát ảnh cho thấy xe ở xa, kích thước nhỏ gần giao lộ. Giả thuyết: ít chi tiết và kích thước sát ngưỡng khiến confidence thấp hoặc model không phát hiện được. CSV không chứa dự đoán dưới 0.25, nên ví dụ này chỉ khẳng định bỏ sót ở ngưỡng hiển thị/đánh giá precision và recall.
- **Nhận nhầm lớp — `d19_070.jpg`:** nhãn test gán chiếc xe chuyên dụng bên phải là `truck`, box `(327, 126, 480, 195)`. Model dự đoán `car` với confidence 0.5681, box `(324.6, 122.6, 480, 196)`, chồng lên nhãn truck với IoU khoảng 0.93. Đây là lỗi phân lớp dù vị trí box khá sát: tạo FP cho car và FN cho truck. Ảnh cho thấy xe dạng pickup gắn thùng/hộp dụng cụ chuyên dụng phía sau. Giả thuyết: phần cabin và đầu xe giống pickup thông thường khiến model nhầm sang car, trong khi dữ liệu truck còn ít. Quy tắc lớp của bài yêu cầu phân biệt theo phần thùng chuyên dụng.

Các ví dụ đối chiếu theo nhãn test đã chốt và CSV kết quả, không dùng để sửa test hoặc chọn lại cấu hình sau khi xem điểm.

### Nhận xét về active learning

Vòng 0 dùng danh sách seed 42 trải khá đều trên 7 đoạn ghi. Các vòng sau tập trung theo sự thiếu chắc chắn của model: vòng 1 có 6/15 ảnh từ R07, vòng 2 có 6/15 ảnh từ R08 và 5/15 ảnh từ R03. Vì thế, cách chọn mới ưu tiên các trường hợp model khó xử lý hơn là giữ phân bố đều theo đoạn ghi. Công cụ còn lọc khoảng cách thời gian và ảnh gần trùng để hạn chế chọn lặp nội dung.

Kết quả vòng 1 cho thấy tập ảnh được chọn và sửa nhãn có ích trong thí nghiệm này, đặc biệt với truck. Tuy nhiên, mức giảm ở vòng 2 cho thấy thêm ảnh bất định không bảo đảm điểm test tăng ở mọi lượt. Chưa có đối chứng chọn ngẫu nhiên thêm cùng số ảnh và chưa lặp lại nhiều seed, nên chưa đủ bằng chứng để khẳng định active learning luôn hiệu quả hơn chọn ngẫu nhiên.

## 5. Giới hạn

Bộ test chỉ gồm 30 ảnh từ ba đoạn ghi, với nhiều car nhưng ít truck và pedestrian. Các khung hình trong cùng đoạn có thể tương quan về cảnh, thời tiết và góc quay; vì thế kết quả chưa đại diện cho mọi điều kiện giao thông. Chỉ vài lỗi ở lớp ít mẫu cũng có thể làm AP50 dao động đáng kể. Nhãn do cá nhân gán còn có nguy cơ thiếu vật hoặc chưa nhất quán giữa car và truck; độ chính xác của phép đo phụ thuộc bộ nhãn này.

Bài dừng sau khi hoàn thành vòng 2, đủ hai vòng active learning bắt buộc. Không chạy vòng 3 tùy chọn. `models/final.pt` là bản sao model vòng 2, đúng yêu cầu lấy vòng cuối đã train và nhập kết quả; không thay bằng model vòng 1 chỉ vì điểm test cao hơn. Bản model cuối đã được đối chiếu SHA-256 với `results/round2/model.pt` và `results/round2/metrics.json`.

Nếu có thêm hai giờ, hướng tiếp theo là kiểm tính nhất quán của nhãn train, tập trung trường hợp pickup/xe chuyên dụng và vật nhỏ; xem các ảnh pool mới model chọn để cân nhắc vòng 3. Nếu bổ sung một thí nghiệm đối chứng, sẽ dùng ngân sách nhãn tương đương và nhiều seed để so sánh chọn ngẫu nhiên với active learning, đồng thời giữ cấu hình đã định trước và không dùng điểm test để chọn cấu hình. Không sửa bộ test đã chốt; mọi thí nghiệm thêm cần lưu riêng, ghi rõ thiết kế và giới hạn.
