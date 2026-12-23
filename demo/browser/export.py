"""Export the final fusion model for browser inference with FP16 weight storage."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from demo.app import checkpoint_folder, model, training_ids
from models.vit import MEAN, PADDING_RGB, SIZE, STD, load_image
from utils.text import CHAR_MAP, clean_title


class TitleEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, token_ids, attention_mask):
        return self.encoder(input_ids=token_ids, attention_mask=attention_mask).last_hidden_state[:, :1]


class ThumbnailEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, pixels):
        vit = self.encoder
        patches = vit.conv_proj(pixels).flatten(2).transpose(1, 2)
        features = torch.cat((vit.class_token, patches), dim=1) + vit.pos_embedding
        return vit.norm(vit.tail(vit.prefix(features)))[:, :1]


class Fusion(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, text, image):
        # Match the original checkpoint's FP16 encoder-feature rounding.
        logits = self.head(text.half().float(), image.half().float(), None)
        return torch.sigmoid(logits.float())


def store_fp16_weights(source, destination):
    graph = onnx.load(source)
    casts = []
    for weight in graph.graph.initializer:
        if weight.data_type != TensorProto.FLOAT or len(weight.dims) < 2 or np.prod(weight.dims) < 4096:
            continue
        name = weight.name
        stored = name + "_storage_fp16"
        weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight).astype(np.float16), stored))
        casts.append(helper.make_node("Cast", [stored], [name], to=TensorProto.FLOAT))
    original_nodes = list(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend(casts)
    graph.graph.node.extend(original_nodes)
    onnx.checker.check_model(graph)
    onnx.save(graph, destination)


def export(module, inputs, labels, output, destination, fp16_weights=False):
    temp = destination.with_suffix(".fp32.onnx")
    path = temp if fp16_weights else destination
    print(f"Exporting {destination.name}", flush=True)
    with torch.no_grad():
        torch.onnx.export(module.eval(), inputs, path, input_names=labels, output_names=[output],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    if fp16_weights:
        store_fp16_weights(temp, destination)
        temp.unlink()
    print(f"{destination.name}: {destination.stat().st_size:,} bytes", flush=True)
    gc.collect()


def numpy_inputs(tokenizer, title):
    tokens = tokenizer(clean_title(title), padding="max_length", truncation=True,
                       max_length=64, return_tensors="np")
    mask = np.where(tokens.attention_mask[:, None, None, :], 0, np.finfo(np.float32).min).astype(np.float32)
    return {"token_ids": tokens.input_ids.astype(np.int64), "attention_mask": mask}


def verify(model_dir, original, samples):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    def session(name):
        return onnxruntime.InferenceSession(str(model_dir / f"{name}.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    text, vision, fusion = (session(name) for name in ("title", "thumbnail", "fusion"))
    rows = []
    for title, image in samples:
        image_input = load_image(image).unsqueeze(0).numpy()
        text_feature, = text.run(None, numpy_inputs(original.encoders.tokenizer, title))
        image_feature, = vision.run(None, {"pixels": image_input})
        result, = fusion.run(None, {"text": text_feature, "image": image_feature})
        expected = float(original.predict([(title, image)])[0])
        actual = float(result[0])
        if abs(expected - actual) > 0.015 or (expected >= 0.5) != (actual >= 0.5):
            raise RuntimeError(f"Prediction diverged for {title!r}: {expected:.6f} vs {actual:.6f}")
        rows.append({"title": title, "input": image.name, "original": expected, "onnx": actual})
        print(f"Verified {title!r}: {expected:.6f} vs {actual:.6f}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-image", type=Path, action="append", default=[])
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)
    original = model()
    text = original.encoders.text
    text.config._attn_implementation = "eager"
    inputs = numpy_inputs(original.encoders.tokenizer, "Model verification")
    export(TitleEncoder(text), tuple(torch.from_numpy(x) for x in inputs.values()),
           list(inputs), "features", target / "title.onnx", fp16_weights=True)
    export(ThumbnailEncoder(original.encoders.vision), (torch.zeros(1, 3, SIZE, SIZE),),
           ["pixels"], "features", target / "thumbnail.onnx", fp16_weights=True)
    features = torch.zeros(1, 1, original.encoders.dim)
    export(Fusion(original.head), (features, features), ["text", "image"],
           "probability", target / "fusion.onnx")

    tokenizer = checkpoint_folder() / "encoders" / "text"
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(tokenizer / name, target / name)
    spec = {
        "max_length": original.encoders.max_len, "size": SIZE, "mean": MEAN, "std": STD,
        "padding": PADDING_RGB, "title_char_map": {chr(k): v for k, v in CHAR_MAP.items()},
        "training_ids": sorted(training_ids()),
    }
    (target / "config.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    if args.verify_image:
        titles = ["YouTube Developers Live: Embedded Web Player Customization",
                  "I RECREATED Every Video Game In Real Life!", "Tôi tái hiện các tựa game"]
        samples = [(title, path.resolve()) for path in args.verify_image for title in titles]
        results = verify(target, original, samples)
        (target.parent / "verification.json").write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
