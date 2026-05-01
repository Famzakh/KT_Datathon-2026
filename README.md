📌 Pipeline theo 7 Phase

Phase 1 – Data Preparation
Dữ liệu đầu vào được tiền xử lý và tách thành hai biến mục tiêu riêng biệt: Revenue và COGS, nhằm giảm ảnh hưởng của biến động tỷ suất lợi nhuận.

Phase 2 – Feature Engineering
Các đặc trưng thời gian (ví dụ: dayofweek, month, …) được sử dụng để hỗ trợ mô hình học được tính chu kỳ trong dữ liệu chuỗi thời gian.

Phase 3 – Data Splitting
Áp dụng TimeSeriesSplit (3-Fold) để chia dữ liệu theo thứ tự thời gian: train trên quá khứ và validation trên tương lai gần, tránh hiện tượng look-ahead bias.

Phase 4 – Model Initialization
Khởi tạo ba mô hình Gradient Boosting:

XGBoost
LightGBM
CatBoost

Tất cả đều được cấu hình để tối ưu trực tiếp theo MAE.

Phase 5 – Model Training
Ở mỗi fold, các mô hình được huấn luyện song song trên tập train và đánh giá trên tập validation, sử dụng early stopping (100 rounds) để tự động dừng khi không còn cải thiện.

Phase 6 – Prediction & Blending
Dự đoán từ ba mô hình được kết hợp bằng phương pháp blending có trọng số:
0.4 (XGBoost) + 0.4 (LightGBM) + 0.2 (CatBoost) để tạo ra kết quả cuối cùng.

Phase 7 – Evaluation
Hiệu năng mô hình được đánh giá chủ yếu bằng MAE, phù hợp với mục tiêu tối ưu của các mô hình. Bên cạnh đó, hai chỉ số bổ sung là RMSE và R² cũng được sử dụng để phân tích sâu hơn: RMSE giúp phát hiện các sai số lớn (outliers), trong khi R² phản ánh mức độ giải thích biến thiên của dữ liệu. Các chỉ số được tính trên từng fold và lấy trung bình để đánh giá tổng thể.
