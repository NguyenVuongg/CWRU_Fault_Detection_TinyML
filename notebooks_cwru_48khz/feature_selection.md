# Cơ sở chọn đặc trưng cho CWRU 48 kHz Hybrid

## Thiết kế bộ đặc trưng

| Bộ | Time | Order | Envelope | Tổng | Vai trò |
| --- | ---: | ---: | ---: | ---: | --- |
| `full` | 5 | 12 | 9 | 26 | Đối chứng giữ riêng từng hài |
| `merged` | 5 | 10 | 7 | 22 | Cấu hình huấn luyện ưu tiên Macro-F1 theo file |
| `time_envelope` | 5 | 0 | 7 | 12 | Đối chứng để đo đóng góp của phổ tín hiệu rung trực tiếp |
| `compact_time_envelope` | 2 | 0 | 7 | 9 | Phương án gọn để đánh giá cho TinyML |

1. **Giữ dấu hiệu vật lý.** Phổ envelope biểu diễn tần số lặp của va đập do lỗi vòng ngoài (BPFO), vòng trong (BPFI) và viên bi (BSF). Trong các hài BSF, bậc chẵn có thể nổi bật vì điểm lỗi trên viên bi tiếp xúc với cả hai vòng trong một vòng quay. Nhánh Order của dự án dùng phổ tín hiệu rung trực tiếp và được giữ trong bộ 22 để kiểm tra giá trị dự đoán bổ sung. [Randall & Antoni, 2011](https://doi.org/10.1016/j.ymssp.2010.07.017) · [Smith & Randall, 2015](https://doi.org/10.1016/j.ymssp.2015.04.021)
2. **Gộp các cặp hài gần nhau.** Cửa sổ 8.192 mẫu ở 48 kHz có khoảng cách bin FFT là 5,859 Hz. Ở 1.797 RPM, BPFO h2 và BSF h3 cách 2,977 Hz, còn BPFO h3 và BPFI h2 cách 2,280 Hz. Trong từng phổ, dự án lấy biên độ lớn nhất trên hợp hai vùng tìm đỉnh. Cột gộp đại diện cho đỉnh mạnh nhất của cụm hài. Việc xác định nguồn lỗi cần thêm các dấu hiệu khác. Tài liệu hỗ trợ việc kiểm tra độ phân giải và các hài chồng lấn. Phép lấy cực đại là quy tắc của dự án. [Siddique và cộng sự, 2026](https://doi.org/10.3390/machines14101140) · [Mã nhóm hài](../src/order.py)
3. **Kiểm tra thông tin dư thừa.** Với cách tính hiện tại, RMS² = STD² + mean². Trên trung vị từng file phát triển, Spearman giữa RMS và STD là 0,951. Notebook dùng mức liên hệ này để đề xuất hai phép thử bỏ riêng từng cột. Bộ 9 giữ STD để mô tả mức rung và kurtosis để mô tả mức độ xuất hiện của các biên độ cực trị, cùng 7 cột Envelope. Phép thử 9 cột đánh giá tác động chung khi bỏ RMS, peak, skewness và nhánh Order so với bộ 22. [Bienefeld và cộng sự, 2023](https://doi.org/10.3390/e25091278) · [Peng và cộng sự, 2005](https://doi.org/10.1109/TPAMI.2005.159)
4. **Huấn luyện lại để so sánh.** Cách làm theo hướng *wrapper* dùng cùng MLP, phân hoạch và cấu hình huấn luyện cho các ứng viên. Notebook 03 xếp hạng theo Macro-F1 theo file, tiếp theo là Accuracy rồi số cột. Macro-F1 lấy trung bình F1 của bốn lớp, nên các bản ghi Normal ít hơn vẫn có trọng số lớp ngang với các lớp lỗi. Bộ 22 được cố định trong cấu hình sau khảo sát. [Sahraoui và cộng sự, 2023](https://doi.org/10.1177/16878132231183862)

## Đánh giá và giới hạn

- [Notebook 03](03_build_features.ipynb) dùng 30 file phát triển và 2 fold theo file với hai seed 42, 43. `feature_candidate_summary.csv` lưu điểm trung bình, độ lệch chuẩn qua seed và bộ được chọn. `feature_candidate_metrics_by_seed.csv` lưu kết quả từng seed.
- [Notebook 04](04_training.ipynb) so sánh bộ 22 và bộ 9 trên **cùng 10 file giữ lại** từ phân hoạch seed 42, fold 0. Các file này nằm ngoài tập phát triển của notebook 03. Mỗi bộ được huấn luyện lại với 10 seed trên cùng 30 file. Bảng `evaluation_feature_holdout/paper_summary.csv` lưu điểm theo file và cửa sổ. Độ lệch chuẩn ở đây mô tả biến động do huấn luyện trên một phân hoạch cố định. [Varma & Simon, 2006](https://doi.org/10.1186/1471-2105-7-91)
- CV bốn fold trên toàn bộ 40 file là kết quả mô tả cho cấu hình đã chọn. Cả CV và phép giữ lại chia theo **bản ghi**, nên các bản ghi từ cùng ổ có thể xuất hiện ở cả hai phía. Bốn bản ghi Normal drive-end là các phép đo dưới tải khác nhau của cùng một ổ khỏe. Để đánh giá khả năng tổng quát đủ bốn lớp sang ổ mới, cần dữ liệu có thêm ổ khỏe độc lập và phân hoạch theo ổ vật lý. [Vieira và cộng sự, 2026](https://doi.org/10.1016/j.ymssp.2026.114640) · [Siddique và cộng sự, 2026](https://doi.org/10.3390/machines14101140)
- Bộ 9 cho phép bỏ phổ tín hiệu rung trực tiếp khi triển khai riêng khâu trích đặc trưng. Notebook hiện tạo đủ bảng 26 cột để so sánh. MLPerf Tiny cung cấp cơ sở cho các chỉ tiêu chất lượng dự đoán, độ trễ và năng lượng ở bước suy luận. Để đánh giá tác động của việc giảm đặc trưng, phép đo trên MCU của dự án cần bao gồm cả bước trích đặc trưng và suy luận. [Banbury và cộng sự, 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/da4fb5c6e93e74d3df8527599fa62642-Paper-round1.pdf)

## Kết quả so sánh

| Giao thức | Bộ | Đơn vị | Accuracy | Macro-F1 |
| --- | --- | --- | ---: | ---: |
| CV nội bộ trên 30 file phát triển, 2 seed | 22 cột | File | 96,67% | 93,68% |
| CV nội bộ trên 30 file phát triển, 2 seed | 9 cột | File | 90,00% | 91,43% |
| Giữ lại 10 file, 10 lần huấn luyện | 22 cột | File | 80,00% | 83,75% |
| Giữ lại 10 file, 10 lần huấn luyện | 9 cột | File | 80,00% | 83,75% |
| Giữ lại 1.050 cửa sổ từ 10 file, 10 lần huấn luyện | 22 cột | Cửa sổ | 81,38% | 83,01% |
| Giữ lại 1.050 cửa sổ từ 10 file, 10 lần huấn luyện | 9 cột | Cửa sổ | 85,32% | 88,59% |

Bộ 22 dẫn đầu trên tập phát triển. Trên phân hoạch giữ lại, hai bộ cùng dự đoán đúng 8/10 file ở mỗi seed. Bộ 9 đạt Macro-F1 theo cửa sổ cao hơn 5,59 điểm phần trăm. Các cửa sổ trong cùng bản ghi có tương quan, nên phép so sánh theo file vẫn là chỉ tiêu chính. [Notebook khảo sát](03_build_features.ipynb) · [Notebook kết quả](05_grouped_diagnosis.ipynb)

## Đoạn có thể dùng trong báo cáo

> Nghiên cứu xây dựng tập ứng viên từ thống kê miền thời gian và biên độ các hài đặc trưng của vòng bi trong phổ tín hiệu rung và phổ đường bao. Hai hài cách nhau dưới một bin FFT được biểu diễn bằng biên độ cực đại trên hợp hai vùng tìm đỉnh. Tác động của việc gộp hài và lược bỏ các thống kê thời gian được khảo sát bằng cách huấn luyện lại cùng MLP trên cùng phân hoạch phát triển. Bộ 22 đặc trưng được chọn theo Macro-F1 mức bản ghi và so sánh với bộ gọn 9 đặc trưng trên 10 bản ghi giữ lại. Phân hoạch theo bản ghi đánh giá khả năng dự đoán bản ghi khác trong CWRU. Khả năng tổng quát sang ổ bi độc lập cần được kiểm chứng trên dữ liệu bổ sung.

[Tài liệu tham khảo BibTeX](feature_selection.bib) · [Notebook tổng hợp kết quả](05_grouped_diagnosis.ipynb)
