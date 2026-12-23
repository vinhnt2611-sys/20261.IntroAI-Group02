"use strict";

const youtubeForm = document.querySelector("#youtube-form");
const manualForm = document.querySelector("#manual-form");
const videoUrl = document.querySelector("#video-url");
const imageInput = document.querySelector("#image");
const imagePreview = document.querySelector("#image-preview");
const inputThumbnail = document.querySelector("#input-thumbnail");
const imageName = document.querySelector("#image-name");
const removeImage = document.querySelector("#remove-image");
const result = document.querySelector("#result");
const splitResults = document.querySelector("#split-results");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const errorMessage = document.querySelector("#error-message");
const localDemo = document.querySelector("#local-demo");
const thumbnail = document.querySelector("#thumbnail");
const inBrowser = document.querySelector('meta[name="browser-model"]') !== null;
const controls = document.querySelectorAll(".mode input, .actions button, #image, #remove-image");
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 2 });
const imageTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const maxImageBytes = 8 * 1024 * 1024;
const usesLocalTunnel = [".gradio.live", ".lhr.life", ".trycloudflare.com"].some(
    (suffix) => window.location.hostname.endsWith(suffix),
);
let manualImage;
let manualPreviewUrl;
let previewUrl;

if (inBrowser) {
    document.querySelector("#browser-model-note").hidden = false;
}

for (const mode of document.querySelectorAll(".mode input")) {
    mode.addEventListener("change", () => {
        youtubeForm.hidden = mode.value !== "youtube";
        manualForm.hidden = mode.value !== "manual";
        error.hidden = true;
    });
}

document.querySelector("#sample").addEventListener("click", () => {
    videoUrl.value = "https://youtu.be/M7lc1UVf-VE";
    youtubeForm.requestSubmit();
});

function showError(message, offerLocal = false) {
    errorMessage.textContent = message;
    localDemo.hidden = !offerLocal || !usesLocalTunnel;
    error.hidden = false;
}

function setManualImage(image, pasted = false) {
    if (manualPreviewUrl) {
        URL.revokeObjectURL(manualPreviewUrl);
        manualPreviewUrl = undefined;
    }
    manualImage = image;
    imagePreview.hidden = !image;
    error.hidden = true;
    if (image) {
        manualPreviewUrl = URL.createObjectURL(image);
        inputThumbnail.src = manualPreviewUrl;
        imageName.textContent = pasted ? "Đã dán ảnh từ clipboard" : image.name;
    } else {
        inputThumbnail.removeAttribute("src");
        imageName.textContent = "";
    }
}

function acceptImage(image, pasted = false) {
    if (image.type && !imageTypes.has(image.type)) {
        showError("Hãy dùng ảnh JPG, PNG hoặc WebP.");
        return false;
    }
    if (image.size > maxImageBytes) {
        showError("Ảnh vượt quá giới hạn 8 MB.");
        return false;
    }
    setManualImage(image, pasted);
    return true;
}

imageInput.addEventListener("change", () => {
    const image = imageInput.files[0];
    if (image && !acceptImage(image)) {
        imageInput.value = "";
    }
});

removeImage.addEventListener("click", () => {
    imageInput.value = "";
    setManualImage(undefined);
    imageInput.focus();
});

document.addEventListener("paste", (event) => {
    if (manualForm.hidden || imageInput.disabled || !event.clipboardData) {
        return;
    }
    const { files, items } = event.clipboardData;
    const image = Array.from(files).find((file) => file.type.startsWith("image/"))
        ?? Array.from(items).find((item) => item.kind === "file" && item.type.startsWith("image/"))?.getAsFile();
    if (image) {
        event.preventDefault();
        if (acceptImage(image, true)) {
            imageInput.value = "";
        }
    }
});

function showResult(prediction, image) {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = undefined;
    }
    if (image) {
        previewUrl = URL.createObjectURL(image);
    }
    thumbnail.src = prediction.thumbnail_url ?? previewUrl;
    document.querySelector("#result-title").textContent = prediction.title;
    const channel = document.querySelector("#channel");
    channel.textContent = prediction.channel ?? "";
    channel.hidden = !prediction.channel;

    const probability = percent.format(prediction.probability);
    const verdict = showVerdict(document.querySelector("#verdict"), prediction.is_clickbait);
    document.querySelector("#probability").textContent = probability;
    document.querySelector("#meter").value = prediction.probability;
    const individualScores = { roberta: prediction.roberta_probability, vit: prediction.vit_probability };
    splitResults.hidden = !Object.values(individualScores).every(Number.isFinite);
    if (!splitResults.hidden) {
        for (const [name, score] of Object.entries(individualScores)) {
            document.querySelector(`#${name}-probability`).textContent = percent.format(score);
            showVerdict(document.querySelector(`#${name}-verdict`), score >= 0.5);
        }
    }
    document.querySelector("#training-note").hidden = !prediction.seen_in_training;
    result.hidden = false;
    status.classList.add("sr-only");
    status.textContent = `Kết quả Final: ${verdict}. Xác suất clickbait ${probability}.`;
}

function showVerdict(element, isClickbait) {
    element.textContent = isClickbait ? "Clickbait" : "Không clickbait";
    element.dataset.clickbait = String(isClickbait);
    return element.textContent;
}

async function predict(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const image = form === manualForm ? manualImage : undefined;
    error.hidden = true;
    if (form === manualForm && !image) {
        showError("Hãy chọn tệp hoặc nhấn Ctrl+V để dán ảnh thu nhỏ.");
        imageInput.focus();
        return;
    }
    result.hidden = true;
    status.classList.remove("sr-only");
    const data = new FormData(form);
    if (image) {
        data.set("image", image, image.name || "thumbnail");
    }
    for (const control of controls) {
        control.disabled = true;
    }
    status.textContent = "Đang phân tích tiêu đề và ảnh thu nhỏ…";
    try {
        if (inBrowser) {
            const { predictInBrowser } = await import("./browser.mjs?v=2");
            const prediction = await predictInBrowser(data, (message) => { status.textContent = message; });
            showResult(prediction, image);
            return;
        }
        const response = await fetch("/api/predict", { method: "POST", body: data });
        const prediction = await response.json().catch(() => null);
        if (!response.ok || typeof prediction?.probability !== "number") {
            status.textContent = "";
            if (prediction?.error) {
                showError(prediction.error);
            } else if ([502, 503, 504].includes(response.status)) {
                showError(`Kết nối tới máy chủ demo bị gián đoạn (HTTP ${response.status}). Hãy thử lại sau.`, true);
            } else {
                showError(`Không nhận được kết quả (HTTP ${response.status}). Hãy thử lại sau.`);
            }
            return;
        }
        showResult(prediction, image);
    } catch (problem) {
        status.textContent = "";
        if (problem instanceof TypeError) {
            showError("Mất kết nối với demo. Hãy thử lại.", true);
        } else {
            showError(problem.message);
        }
    } finally {
        for (const control of controls) {
            control.disabled = false;
        }
    }
}

youtubeForm.addEventListener("submit", predict);
manualForm.addEventListener("submit", predict);
