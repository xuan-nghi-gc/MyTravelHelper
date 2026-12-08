# MyTravelHelper
Ứng dụng NLP du lịch chạy mô hình Hugging Face trên CPU, giao diện Streamlit. Không gọi Inference Providers, không cần token, không đặt phòng/tour thật.

## 1. Cài đặt trên Windows / VS Code
Giải nén ZIP, mở thư mục MyTravelHelper trong VS Code. Dùng Python 3.11 hoặc 3.12 (64-bit); cài extension Python và Jupyter. Mở Terminal PowerShell tại thư mục chứa app.py.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```
Nếu chỉ có Python 3.11, đổi `-3.12` thành `-3.11`. Không cần activate nên tránh lỗi execution policy. Yêu cầu mạng lúc tải lần đầu; đề xuất RAM máy 8 GB, trống đĩa 5 GB trở lên (khuyến nghị, không phải benchmark). `requirements.txt` nhắm Windows x86-64/Linux x86-64; macOS/ARM cần chọn wheel torch phù hợp.

## 2. Notebook
Mở MyTravelHelper.ipynb, Select Kernel → Python Environments → `.venv`. Chạy Run All (cell cài thư viện đã được hướng dẫn ở terminal, không tự cài lại). Khi cell chạy model cần tải khoảng 1.51 GB trọng số cộng tokenizer. Nếu lỗi mạng, chạy lại cell. Notebook tự in phiên bản, tìm model, đo thời gian, chạy 3 pipeline và các chức năng, ghi kết quả kiểm thử kỳ vọng/thực tế. Không chỉnh kết quả để làm giả PASS. Lưu notebook có output sau khi chạy. Dừng kernel trước khi chạy app để giải phóng RAM.

## 3. Chạy app
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Mở http://localhost:8501 (hoặc URL terminal hiện). Chọn chế độ, nhập văn bản, bấm Phân tích. Dừng bằng Ctrl+C. Chụp ảnh thật giao diện sau khi chạy để bổ sung vào notebook nếu cần.

## 4. Test
```powershell
.\.venv\Scripts\python.exe -m pytest -q
$env:RUN_LIVE='1'
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_live.py
Remove-Item Env:RUN_LIVE
```
Lần đầu chạy mặc định: 13 unit tests dùng stub + 5 live tests skip. Khi bật RUN_LIVE, 5 bài kiểm thử thật kiểm tra hình dạng output và dữ liệu quy tắc; chất lượng nhãn được đánh giá riêng trong notebook, không bảo đảm luôn đúng. Các test mặc định không cần tải model.

Test thủ công:
| Input | Kỳ vọng (không phải kết quả thực nghiệm) |
|---|---|
| I loved the hotel. | positive |
| The room was filthy. | negative |
| The hotel has 50 rooms. | neutral |
| The room was clean, but the service was terrible. | rooms positive, service negative |
| Breakfast was excellent but the price was high. | food, price |
| Find me a hotel in Paris tomorrow at 9 am for $100. | find a hotel; Paris, tomorrow, 9 am, $100 |
| Book a tour in Rome next Monday. | book a tour; Rome, next Monday |
| How do I get to Tokyo Station? | ask for directions; Tokyo Station |
| (trống) | thông báo nhập văn bản |

## 5. Deploy Cloud (2 điểm nâng cao)
Tạo repo GitHub, đưa các file của thư mục này lên (không đưa .venv, cache, trọng số). Đăng nhập https://share.streamlit.io/ → Create app → chọn repo, branch main, main file app.py; Advanced settings chọn Python 3.12 (hoặc 3.11 nếu có). Deploy. Đọc log và kiểm tra cả hai chế độ. Copy URL thật của app vào mục cuối notebook, ghi kết quả cloud và lưu. Chưa triển khai trên tài khoản người dùng; không có URL giả. Cloud miễn phí có giới hạn RAM, app nạp tối đa một pipeline tại một thời điểm nhưng có thể vẫn vượt hạn mức; nếu OOM, reboot app rồi xem log, cân nhắc mô hình nhỏ hơn và cập nhật notebook/test nếu thay model. Không cần mua credits. Hướng dẫn chính thức: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## 6. Giới hạn
ABSA = dò từ khóa khía cạnh rồi phân loại cảm xúc từng mệnh đề, không phải mô hình ABSA chuyên biệt; không hiểu tốt khía cạnh ngầm, phủ định phức tạp hay nhiều khía cạnh trái ngược cùng mệnh đề. Zero-shot multi-label có ngưỡng tùy chỉnh, điểm không phải xác suất hiệu chuẩn. NER nhận PER/ORG/LOC, ngày giờ và ngân sách từ regex, không có chuẩn hóa lịch. Tiếng Anh là phạm vi test chính, tiếng Việt thử nghiệm (NER không được model card xác nhận). Văn bản giới hạn 1200 ký tự; tokenizer vẫn có thể cắt văn bản nhiều token. Model được chạy cục bộ; mạng chỉ dùng để tải, tìm kiếm model, deploy. Không cam kết hiệu năng hoặc độ chính xác khi chưa đo.

## 7. Nộp bài
Notebook có output thực tế, app.py, travel_nlp.py, requirements.txt, tests/ (bổ sung), README.md (bổ sung), cấu hình Streamlit. Không nộp trọng số/cache. Deployment cần bạn thao tác tài khoản GitHub/Streamlit. 
