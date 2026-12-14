"""
Download the thumbnail of every video in data/dataset.csv to data/<thumbnail_path>
(data/Thumbnail/<video_id>.jpg), where the image and fusion models read them.

    .venv/Scripts/python.exe src/download_thumbnails.py              # every missing thumbnail
    .venv/Scripts/python.exe src/download_thumbnails.py --limit 20   # only the first 20, to try it

Each thumbnail comes from its URL in dataset.csv (YouTube's image server). Thumbnails
already on disk are skipped, so the script can be stopped and run again. A video
removed from YouTube since the dataset was made has no thumbnail any more; those are
counted at the end. Some thumbnails are WebP images saved under .jpg, as in the
original dataset: the models read them by content, not by extension.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import requests

from utils.data import IMAGE, load_data
from utils.paths import DATA


def download(url, path):
    """'ok', 'skipped' (already on disk) or 'missing'."""
    if path.exists():
        return "skipped"
    try:
        r = requests.get(url, timeout=20)
    except requests.RequestException:
        return "missing"
    if not r.ok or len(r.content) < 2000:   # YouTube serves a small placeholder for removed videos
        return "missing"
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(r.content)
    temp.replace(path)
    return "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, help="download only the first N videos")
    p.add_argument("--workers", type=int, default=16, help="parallel downloads")
    args = p.parse_args()

    df = load_data()
    if args.limit:
        df = df.head(args.limit)
    paths = [DATA / rel for rel in df[IMAGE]]
    for folder in {path.parent for path in paths}:
        folder.mkdir(parents=True, exist_ok=True)

    counts = {"ok": 0, "skipped": 0, "missing": 0}
    with ThreadPoolExecutor(args.workers) as pool:
        for i, status in enumerate(pool.map(download, df["thumbnail_url"], paths), 1):
            counts[status] += 1
            if i % 1000 == 0 or i == len(paths):
                print(f"{i}/{len(paths)}: {counts}", flush=True)
    print(f"done: {counts['ok']} downloaded, {counts['skipped']} already there, "
          f"{counts['missing']} no longer on YouTube")


if __name__ == "__main__":
    main()
