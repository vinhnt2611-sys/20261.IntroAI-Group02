import * as ort from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.mjs";

const modelDirectory = new URL("./model/", import.meta.url);
const sessions = new Map();
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
let processorPromise;

function loadJson(name) {
    return fetch(new URL(name, modelDirectory)).then((response) => {
        if (!response.ok) throw new Error(`Không tải được cấu hình model (HTTP ${response.status}).`);
        return response.json();
    });
}

function processor() {
    if (!processorPromise) {
        processorPromise = Promise.all([loadJson("config.json"), loadJson("tokenizer.json"),
                                        loadJson("tokenizer_config.json")])
            .then(([config, tokenizerJson, tokenizerConfig]) => ({
                config, tokenizer: new Tokenizer(tokenizerJson, tokenizerConfig),
                trainingIds: new Set(config.training_ids),
            }))
            .catch((error) => { processorPromise = undefined; throw error; });
    }
    return processorPromise;
}

function session(name, label) {
    if (!sessions.has(name)) {
        postMessage({ progress: `Đang tải model ${label}. Lần đầu có thể mất vài phút…` });
        const url = new URL(`${name}.onnx`, modelDirectory).href;
        const pending = ort.InferenceSession.create(url, { executionProviders: ["wasm"], graphOptimizationLevel: "basic" })
            .catch(() => {
                sessions.delete(name);
                throw new Error(`Không tải được model ${label}. Hãy kiểm tra kết nối hoặc thử trên máy có nhiều RAM hơn.`);
            });
        sessions.set(name, pending);
    } else {
        postMessage({ progress: `Đang phân tích ${label}…` });
    }
    return sessions.get(name);
}

export function titleTensors(title, config, tokenizer) {
    const cleaned = Array.from(title.normalize("NFKC"), (c) => config.title_char_map[c] ?? c)
        .join("").replace(/\s+/gu, " ").trim();
    if (!cleaned) throw new Error("Hãy nhập tiêu đề video.");
    if (title.length > 500) throw new Error("Tiêu đề tối đa 500 ký tự.");
    const { ids, attention_mask } = tokenizer.encode(cleaned);
    const length = config.max_length;
    const tokens = new BigInt64Array(length).fill(1n);
    const mask = new Float32Array(length).fill(-3.4028234663852886e38);
    for (let i = 0; i < Math.min(length, ids.length); i++) {
        tokens[i] = BigInt(ids[i]);
        mask[i] = attention_mask[i] ? 0 : mask[i];
    }
    if (ids.length > length) tokens[length - 1] = BigInt(ids[ids.length - 1]);
    return {
        token_ids: new ort.Tensor("int64", tokens, [1, length]),
        attention_mask: new ort.Tensor("float32", mask, [1, 1, 1, length]),
    };
}

async function thumbnailTensor(blob, config) {
    let image;
    try {
        image = await createImageBitmap(blob);
    } catch {
        throw new Error("Không đọc được ảnh. Hãy thử ảnh JPG, PNG hoặc WebP khác.");
    }
    try {
        if (image.width * image.height > 24_000_000) throw new Error("Hãy chọn ảnh có dưới 24 triệu điểm ảnh.");
        const { size, mean, std, padding } = config;
        const canvas = new OffscreenCanvas(size, size);
        const context = canvas.getContext("2d", { willReadFrequently: true });
        const scale = size / Math.max(image.width, image.height);
        const width = Math.max(1, Math.round(image.width * scale));
        const height = Math.max(1, Math.round(image.height * scale));
        context.fillStyle = `rgb(${padding.join(",")})`;
        context.fillRect(0, 0, size, size);
        context.imageSmoothingQuality = "high";
        context.drawImage(image, Math.floor((size - width) / 2), Math.floor((size - height) / 2), width, height);

        const rgba = context.getImageData(0, 0, size, size).data;
        const plane = size * size;
        const pixels = new Float32Array(3 * plane);
        for (let channel = 0; channel < 3; channel++) {
            for (let i = 0; i < plane; i++) {
                pixels[channel * plane + i] = (rgba[4 * i + channel] / 255 - mean[channel]) / std[channel];
            }
        }
        return new ort.Tensor("float32", pixels, [1, 3, size, size]);
    } finally {
        image.close();
    }
}

async function predict({ title, image, videoId }) {
    const { config, tokenizer, trainingIds } = await processor();
    const tokens = titleTensors(title, config, tokenizer);
    const pixels = await thumbnailTensor(image, config);
    const text = (await (await session("title", "tiêu đề")).run(tokens)).features;
    const vision = (await (await session("thumbnail", "ảnh thu nhỏ")).run({ pixels })).features;
    const head = await session("heads", "phân loại");
    const outputs = await head.run({ text, image: vision });
    const probability = outputs.probability.data[0];
    const robertaProbability = outputs.roberta_probability.data[0];
    const vitProbability = outputs.vit_probability.data[0];
    if ([probability, robertaProbability, vitProbability].some(
        (score) => !Number.isFinite(score) || score < 0 || score > 1,
    )) {
        throw new Error("Model trả về kết quả không hợp lệ. Hãy thử lại.");
    }
    return {
        probability, roberta_probability: robertaProbability, vit_probability: vitProbability,
        is_clickbait: probability >= 0.5, seen_in_training: trainingIds.has(videoId),
    };
}

globalThis.onmessage = async ({ data }) => {
    try {
        postMessage({ result: await predict(data) });
    } catch (error) {
        postMessage({ error: error.message || "Không phân tích được video." });
    }
};
