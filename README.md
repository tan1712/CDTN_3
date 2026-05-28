# Báo cáo dự án: Phân tích điểm sinh viên

## 1. Giới thiệu
Đề tài phân tích điểm sinh viên nhằm xây dựng quy trình hoàn chỉnh từ đọc dữ liệu, tiền xử lý, khám phá dữ liệu, trực quan hóa đến xây dựng và đánh giá mô hình dự đoán.

## 2. Mục tiêu
- Đọc và xử lý dữ liệu điểm sinh viên từ file Excel/CSV.
- Tìm và xử lý dữ liệu thiếu, duplicate, sai định dạng.
- Khám phá dữ liệu bằng các thống kê mô tả và ma trận tương quan.
- Trực quan hóa phân phối điểm, outlier và quan hệ giữa các môn.
- Xây dựng ít nhất một mô hình hồi quy để dự báo điểm.
- Đưa ra insight và đề xuất dựa trên kết quả phân tích.

## 3. Dữ liệu sử dụng
- File mẫu: `student_scores_sample.csv`
- Các cột chính:
  - `StudentID`
  - `Toan`, `Van`, `Anh`, `LapTrinh`, `TrungBinh`
- Dữ liệu bao gồm điểm của 10 sinh viên trong 5 môn.

## 4. Các bước thực hiện
### 4.1 Tiền xử lý dữ liệu
- Đọc dữ liệu bằng Pandas.
- Kiểm tra missing values và xử lý trên từng ô.
- Với cột số, điền giá trị thiếu bằng trung bình (`mean`).
- Với cột không số, điền bằng mode hoặc giá trị `'Unknown'`.
- Loại bỏ các dòng trùng lặp.
- Giữ lại tất cả dòng dữ liệu trừ khi cột chứa toàn bộ giá trị trống.

### 4.2 Khám phá dữ liệu (EDA)
- Thống kê mô tả: trung bình, min, max, độ lệch chuẩn, Q1, Q3.
- Ma trận tương quan giữa các môn học.
- Phát hiện outlier bằng phương pháp IQR.

### 4.3 Trực quan hóa
Các biểu đồ đã triển khai:
- Histogram phân phối điểm.
- Heatmap ma trận tương quan.
- Boxplot phát hiện điểm bất thường.
- Scatter plot so sánh hai biến.
- Biểu đồ mô tả các thống kê thông thường.

### 4.4 Mô hình hóa
- Sử dụng hai mô hình:
  - Linear Regression
  - Random Forest Regression với GridSearchCV
- Đánh giá bằng các chỉ số:
  - RMSE
  - MAE
  - R²
- Chọn mô hình tốt nhất và lưu kết quả vào file `best_model.joblib`.

### 4.5 Giao diện người dùng
- Ứng dụng sử dụng Tkinter.
- Cho phép chọn file Excel/CSV, phân tích và hiển thị kết quả.
- Cung cấp tab để xem:
  - Thông tin tổng quan
  - Dữ liệu đầy đủ
  - EDA
  - Biểu đồ
  - Kết quả mô hình
  - Insight

## 5. Kết quả chính
- Dữ liệu đã được làm sạch và chuẩn hóa.
- Ma trận tương quan giúp xác định môn có liên quan mạnh.
- Biểu đồ boxplot phát hiện được outlier.
- Mô hình regression đã được huấn luyện và đánh giá.
- Mô hình tốt nhất được lưu lại để sử dụng tiếp.

## 6. Hướng dẫn chạy
1. Cài đặt phụ thuộc:
```bash
pip install -r requirements.txt
```
2. Khởi động ứng dụng:
```bash
python phan_tich_diem_sinh_vien.py
```
3. Trong ứng dụng:
- Chọn file Excel hoặc CSV.
- Nhấn `Phân tich`.
- Xem kết quả trên các tab và biểu đồ.

## 7. Gợi ý cải tiến
- Thêm dropdown chọn biến mục tiêu ngay trên giao diện.
- Thêm chức năng lưu báo cáo Excel/PDF và xuất biểu đồ.
- Tích hợp kiểm thử tự động cho `StudentScoreAnalyzer`.
- Mở rộng dữ liệu với nhiều thông tin phụ trợ như số giờ học hoặc vắng mặt.

## 8. File liên quan
- `phan_tich_diem_sinh_vien.py`: chương trình chính.
- `student_scores_sample.csv`: dữ liệu mẫu.
- `requirements.txt`: danh sách thư viện cần cài.
- `best_model.joblib`: mô hình tốt nhất đã lưu.
- `error_log.txt`: file log lỗi nếu có.
