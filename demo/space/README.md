---
title: "IntroAI Group 02 - YouTube Clickbait"
sdk: docker
app_port: 7860
---

# Kiểm tra clickbait YouTube

Demo dùng checkpoint final **RoBERTa + ViT (MLP)** của IT3160E Group 02. Bạn có thể dán đường dẫn YouTube hoặc nhập tiêu đề và dán ảnh thu nhỏ bằng Ctrl+V.

Model đạt F1 trung bình **0,846** trên 5 fold tách theo kênh. Image Docker chứa checkpoint đã ghim phiên bản từ Hugging Face.

[Repo gốc](https://github.com/lkbminh/20261.IntroAI-Group02) · [Checkpoint final](https://huggingface.co/aoimiya/clickbait-models/tree/449c7f7717e21d915d8405b01403548216687cf7/final/roberta_vit_mlp)
