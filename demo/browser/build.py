"""Assemble the static Space from the browser demo, exported model and npm archives."""

import argparse
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

DEMO = Path(__file__).resolve().parents[1]
MODULES = ("browser.mjs", "worker.mjs")
MODELS = ("title.onnx", "thumbnail.onnx", "fusion.onnx", "tokenizer.json", "tokenizer_config.json", "config.json")
RUNTIME = ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")


def copy_members(archive, files, output):
    with tarfile.open(archive) as package:
        for member, name in files.items():
            with package.extractfile(member) as source, (output / name).open("wb") as target:
                shutil.copyfileobj(source, target)


def build(output, archives):
    assets = output / "assets"
    model_dir = assets / "model"
    for name in MODELS:
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"Missing exported model asset: {name}")

    html = (DEMO / "static" / "index.html").read_text(encoding="utf-8")
    html = html.replace("</head>", '    <meta name="browser-model" content="onnx">\n</head>', 1)
    (output / "index.html").write_text(html, encoding="utf-8")
    shutil.copyfile(DEMO / "browser" / "README.md", output / "README.md")
    for name in ("app.js", "styles.css"):
        shutil.copyfile(DEMO / "static" / name, assets / name)
    for name in MODULES:
        shutil.copyfile(DEMO / "browser" / name, assets / name)

    vendor = assets / "vendor"
    vendor.mkdir(exist_ok=True)
    onnx_files = {f"package/dist/{name}": name for name in RUNTIME}
    copy_members(archives / "onnxruntime-web-1.31.1.tgz", onnx_files, vendor)
    source = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/"
    for notice in ("LICENSE", "ThirdPartyNotices.txt"):
        with urlopen(source + notice, timeout=20) as response:
            (vendor / f"onnxruntime-{notice}").write_bytes(response.read())
    copy_members(archives / "huggingface-tokenizers-0.3.0.tgz",
                 {"package/dist/tokenizers.mjs": "tokenizers.mjs", "package/LICENSE": "tokenizers-LICENSE"}, vendor)
    print(f"Static site assembled at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archives", type=Path)
    args = parser.parse_args()
    build(args.output.resolve(), args.archives.resolve())
