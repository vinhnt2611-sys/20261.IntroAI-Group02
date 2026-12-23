const youtubeHosts = new Set(["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"]);
const videoIdPattern = /^[A-Za-z0-9_-]{11}$/;
const maxImageBytes = 8 * 1024 * 1024;
let worker;

function videoId(value) {
    try {
        const url = new URL(value.includes("://") ? value : "https://" + value);
        if (!["https:", "http:"].includes(url.protocol) || url.username || url.password) {
            throw new Error();
        }
        const parts = url.pathname.split("/").filter(Boolean);
        let candidate;
        if (url.hostname === "youtu.be" && parts.length === 1) {
            candidate = parts[0];
        } else if (youtubeHosts.has(url.hostname)) {
            if (parts.length === 1 && parts[0] === "watch") {
                candidate = url.searchParams.get("v");
            } else if (parts.length === 2 && ["shorts", "live", "embed"].includes(parts[0])) {
                candidate = parts[1];
            }
        }
        if (candidate && videoIdPattern.test(candidate)) {
            return candidate;
        }
    } catch {
        // Report the same input error for invalid URLs and unsupported formats.
    }
    throw new Error("Hãy nhập link YouTube hợp lệ của một video hoặc Short.");
}

async function videoDetails(id) {
    const url = "https://www.youtube.com/watch?v=" + id;
    for (const endpoint of ["https://www.youtube.com/oembed", "https://noembed.com/embed"]) {
        try {
            const response = await fetch(`${endpoint}?format=json&url=${encodeURIComponent(url)}`,
                                         { signal: AbortSignal.timeout(8000) });
            if (response.ok) {
                const video = await response.json();
                if (typeof video.title === "string" && video.title.trim()) {
                    return video;
                }
            }
        } catch {
            // Try the other public oEmbed endpoint.
        }
    }
    throw new Error("Không lấy được tiêu đề từ YouTube. Hãy thử nhập tiêu đề và dán ảnh thủ công.");
}

async function videoThumbnail(id) {
    for (const size of ["maxresdefault", "sddefault", "hqdefault"]) {
        const url = `https://i.ytimg.com/vi/${id}/${size}.jpg`;
        try {
            const response = await fetch(url, { signal: AbortSignal.timeout(8000) });
            if (!response.ok) continue;
            const image = await response.blob();
            if (image.type.startsWith("image/") && image.size > 2000 && image.size <= maxImageBytes) {
                return { image, url };
            }
        } catch {
            // Continue with the next thumbnail size.
        }
    }
    throw new Error("Không tải được ảnh thu nhỏ từ YouTube. Hãy thử dán ảnh thủ công.");
}

function scoreInWorker(input, progress) {
    if (!worker) {
        worker = new Worker(new URL("./worker.mjs?v=2", import.meta.url), { type: "module" });
    }
    const activeWorker = worker;
    return new Promise((resolve, reject) => {
        function detach() {
            activeWorker.removeEventListener("message", onMessage);
            activeWorker.removeEventListener("error", onError);
        }
        function onMessage({ data }) {
            if (data.progress) {
                progress(data.progress);
                return;
            }
            detach();
            if (data.error) {
                reject(new Error(data.error));
            } else {
                resolve(data.result);
            }
        }
        function onError() {
            detach();
            activeWorker.terminate();
            worker = undefined;
            reject(new Error("Không khởi động được model. Hãy thử trên trình duyệt Chrome, Edge hoặc Firefox mới."));
        }
        activeWorker.addEventListener("message", onMessage);
        activeWorker.addEventListener("error", onError);
        activeWorker.postMessage(input);
    });
}

export async function predictInBrowser(formData, progress) {
    const youtube = formData.get("mode") === "youtube";
    let image, title, id, channel, thumbnail_url;
    if (youtube) {
        id = videoId(formData.get("url").trim());
        progress("Đang lấy tiêu đề và ảnh thu nhỏ từ YouTube…");
        const [video, thumbnail] = await Promise.all([videoDetails(id), videoThumbnail(id)]);
        title = video.title.trim();
        channel = video.author_name;
        image = thumbnail.image;
        thumbnail_url = thumbnail.url;
    } else {
        title = formData.get("title").trim();
        image = formData.get("image");
    }
    const prediction = await scoreInWorker({ title, image, videoId: id }, progress);
    return { ...prediction, title, channel, thumbnail_url };
}
