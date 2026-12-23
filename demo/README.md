# Demo phát hiện clickbait YouTube

Demo chạy checkpoint `final/roberta_vit_mlp` của nhóm. Trong bảng kết quả của repo, RoBERTa + ViT (MLP) có F1 trung bình cao nhất trên 5 fold tách theo kênh (0,8457) và ROC AUC trung bình 0,9441. Checkpoint final đã huấn luyện trên đủ 18.616 video. Giao diện đánh dấu các video YouTube nằm trong tập huấn luyện.

- **Link YouTube** dùng tiêu đề và thumbnail của video công khai.
- **Nhập thủ công** nhận tiêu đề cùng ảnh JPG, PNG hoặc WebP. Chọn tệp hoặc dán ảnh bằng Ctrl+V (⌘+V trên Mac).
- Demo trả về xác suất clickbait và nhãn ở ngưỡng 0,5.

## Chạy lại trên Windows

Từ thư mục gốc của repo, cài đặt một lần bằng Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
```

Khởi động bằng `.\.venv\Scripts\python.exe demo/app.py` và mở [demo trên máy](http://127.0.0.1:7860/). App dùng trọng số có sẵn tại `models/final/roberta_vit_mlp/` hoặc tự tải đúng checkpoint đã ghim phiên bản từ [Hugging Face](https://huggingface.co/aoimiya/clickbait-models/tree/449c7f7717e21d915d8405b01403548216687cf7/final/roberta_vit_mlp) ở lần đầu (khoảng 846 MB).

Để tạo link chia sẻ tạm thời khi app đang chạy, dùng [localhost.run](https://localhost.run/docs):

```powershell
ssh -R 80:127.0.0.1:7860 nokey@localhost.run
```

Link HTTPS tạm thời cần app và tunnel đang chạy. Tên miền miễn phí có thể được đổi định kỳ.

## Triển khai trên máy chủ

Từ thư mục gốc, Docker có thể đóng gói app và chạy model trên CPU:

```powershell
docker build -t introai-clickbait .
docker run --rm -p 7860:7860 introai-clickbait
```

Khi triển khai trên [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker), dùng `demo/space/README.md` làm README ở gốc Space cùng `Dockerfile`, `.dockerignore`, mã demo, `src/` và `data/dataset.csv`. Docker tải checkpoint final đã ghim khi build. App nghe cổng 7860.

## Bản chạy trong trình duyệt

[Mở demo công khai](https://thanhvinh2611-introai-clickbait.static.hf.space/).

Mã trong `demo/browser/` đóng gói cùng checkpoint cho [Hugging Face Static Spaces](https://huggingface.co/docs/hub/spaces-sdks-static). ONNX lưu các trọng số lớn bằng FP16 và chuyển về FP32 khi tính toán. Người truy cập tải khoảng 420 MB trọng số khi dùng lần đầu.

Demo công khai trả về xác suất từ RoBERTa (tiêu đề), ViT (thumbnail) và model Final RoBERTa + ViT (MLP). Ba head dùng chung hai encoder.

```powershell
python -m pip install onnx==1.24.0 onnxruntime==1.32.0
python demo/browser/export.py demo/.runtime/static-space/assets/model
npm.cmd pack onnxruntime-web@1.31.1 @huggingface/tokenizers@0.3.0 --pack-destination demo/.runtime --ignore-scripts
python demo/browser/build.py demo/.runtime/static-space demo/.runtime
```

Đưa `README.md`, `index.html` và `assets/` trong thư mục đã build lên Space. Bản này xử lý ảnh người dùng dán ngay trong trình duyệt.
