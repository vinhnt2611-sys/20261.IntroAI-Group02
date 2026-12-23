"""Browser demo for the final RoBERTa + ViT (MLP) checkpoint."""

import csv
from functools import lru_cache
from io import BytesIO
import logging
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from urllib.parse import parse_qs, urlsplit

from flask import Flask, jsonify, request, send_from_directory
from huggingface_hub import snapshot_download
from PIL import Image, UnidentifiedImageError
import requests
import torch
from waitress import serve
from werkzeug.exceptions import RequestEntityTooLarge

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
sys.path.insert(0, str(ROOT / "src"))

from models.roberta_vit_mlp import MLPFusionModel
from utils.text import clean_title, get_video

MODEL = "roberta_vit_mlp"
MODEL_REPO = "aoimiya/clickbait-models"
MODEL_REVISION = "449c7f7717e21d915d8405b01403548216687cf7"
MODEL_FOLDER = f"final/{MODEL}"
CHECKPOINT_FILES = {
    "run.json": 1092,
    "fusion.pt": 1591429,
    "encoders/vision.pt": 344408323,
    "encoders/text/model.safetensors": 496242360,
    "encoders/text/config.json": 698,
    "encoders/text/tokenizer.json": 3558905,
    "encoders/text/tokenizer_config.json": 601,
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
MAX_TITLE_LENGTH = 500
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")

app = Flask(__name__, static_folder="static", static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + 64 * 1024
app.config["MAX_FORM_PARTS"] = 8
slots = BoundedSemaphore(2)
inference_lock = Lock()


class InputError(ValueError):
    pass


def checkpoint_folder():
    folder = ROOT / "models" / MODEL_FOLDER
    files = {folder / name: size for name, size in CHECKPOINT_FILES.items()}
    if all(path.is_file() and path.stat().st_size == size for path, size in files.items()):
        return folder
    # The Hub cache is revision-addressed and resumes incomplete downloads.
    snapshot = snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        allow_patterns=[f"{MODEL_FOLDER}/{name}" for name in CHECKPOINT_FILES],
        token=False,
    )
    return Path(snapshot) / MODEL_FOLDER


@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(int(os.getenv("DEMO_TORCH_THREADS", "4")))
    return MLPFusionModel.load(checkpoint_folder(), device=os.getenv("DEMO_DEVICE", "cpu"))


@lru_cache(maxsize=1)
def training_ids():
    dataset = ROOT / "data" / "dataset.csv"
    if not dataset.is_file():
        return frozenset()
    with dataset.open(encoding="utf-8-sig", newline="") as file:
        return frozenset(row["video_id"].strip() for row in csv.DictReader(file, skipinitialspace=True))


def parse_video_id(value):
    value = value.strip()
    if "://" not in value:
        value = "https://" + value
    try:
        url = urlsplit(value)
        if url.scheme not in {"https", "http"} or url.username or url.password:
            raise ValueError
        parts = url.path.strip("/").split("/")
        candidate = ""
        if url.hostname == "youtu.be" and len(parts) == 1:
            candidate = parts[0]
        elif url.hostname in YOUTUBE_HOSTS:
            if parts == ["watch"]:
                candidate = parse_qs(url.query).get("v", [""])[0]
            elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
                candidate = parts[1]
        if VIDEO_ID.fullmatch(candidate):
            return candidate
    except ValueError:
        pass
    raise InputError("Hãy nhập link YouTube hợp lệ của một video hoặc Short.")


def fetch_thumbnail(video_id):
    for size in ("maxresdefault", "sddefault", "hqdefault"):
        url = f"https://i.ytimg.com/vi/{video_id}/{size}.jpg"
        try:
            with requests.get(url, timeout=(4, 6), stream=True, allow_redirects=False) as response:
                if response.status_code != 200:
                    continue
                with BytesIO() as image:
                    for chunk in response.iter_content(64 * 1024):
                        image.write(chunk)
                        if image.tell() > MAX_IMAGE_BYTES:
                            break
                    if 2000 < image.tell() <= MAX_IMAGE_BYTES:
                        return image.getvalue(), url, size
        except requests.RequestException:
            continue
    raise InputError("Không tải được ảnh thu nhỏ của video. Bạn có thể nhập tiêu đề và tải ảnh lên.")


def save_image(raw, path):
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format not in IMAGE_FORMATS:
                raise InputError("Hãy dùng ảnh JPG, PNG hoặc WebP.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InputError("Hãy chọn ảnh có dưới 24 triệu điểm ảnh.")
            image.convert("RGB").save(path, "PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InputError("Không đọc được ảnh. Hãy thử ảnh JPG, PNG hoặc WebP khác.") from error


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/healthz")
def health():
    return {"status": "ok", "model": MODEL}


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return jsonify(error="Ảnh vượt quá giới hạn 8 MB."), 413


@app.after_request
def set_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: https://i.ytimg.com; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    )
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/predict")
def predict():
    if not slots.acquire(blocking=False):
        return jsonify(error="Model đang bận. Hãy thử lại sau vài giây."), 429
    try:
        mode = request.form.get("mode")
        result = {}
        if mode == "youtube":
            video_id = parse_video_id(request.form.get("url", ""))
            try:
                video = get_video(f"https://www.youtube.com/watch?v={video_id}")
            except (requests.RequestException, ValueError, KeyError) as error:
                raise InputError(
                    "Không lấy được tiêu đề từ YouTube. Kiểm tra video còn công khai hoặc thử nhập thủ công."
                ) from error
            title = video["title"]
            raw, url, size = fetch_thumbnail(video_id)
            result.update(channel=video["channel_name"], thumbnail_url=url,
                          thumbnail_size=size, seen_in_training=video_id in training_ids())
        elif mode == "manual":
            title = request.form.get("title", "")
            upload = request.files.get("image")
            if upload is None:
                raise InputError("Hãy tải lên ảnh thu nhỏ.")
            raw = upload.stream.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                raise RequestEntityTooLarge()
        else:
            raise InputError("Hãy chọn link YouTube hoặc nhập thủ công.")

        title = title.strip()
        if not clean_title(title):
            raise InputError("Hãy nhập tiêu đề video.")
        if len(title) > MAX_TITLE_LENGTH:
            raise InputError("Tiêu đề tối đa 500 ký tự.")
        with TemporaryDirectory(prefix="clickbait-") as directory:
            path = Path(directory) / "thumbnail.png"
            save_image(raw, path)
            with inference_lock:
                probability = float(model().predict([(title, path)])[0])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("Model returned an invalid probability")
        return jsonify(**result, title=title, probability=probability,
                       is_clickbait=probability >= 0.5, model=MODEL)
    except InputError as error:
        return jsonify(error=str(error)), 400
    finally:
        slots.release()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.info("Loading %s", MODEL)
    model()
    serve(app, host=os.getenv("DEMO_HOST", "127.0.0.1"),
          port=int(os.getenv("DEMO_PORT", "7860")), threads=4)
