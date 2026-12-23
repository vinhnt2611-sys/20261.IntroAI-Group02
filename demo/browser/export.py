"""Export the final RoBERTa, ViT and fusion predictions for browser inference."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys

from huggingface_hub import snapshot_download
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from demo.app import MODEL_REPO, MODEL_REVISION, checkpoint_folder, model, training_ids
from models.vit import MEAN, PADDING_RGB, SIZE, STD, load_image
from predict import load_model
from utils.text import CHAR_MAP, clean_title

OUTPUTS = ("probability", "roberta_probability", "vit_probability")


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


class PredictionHeads(nn.Module):
    def __init__(self, fusion, roberta, vit):
        super().__init__()
        self.fusion = fusion
        self.roberta = roberta
        self.vit = vit

    def forward(self, text, image):
        # Match the original checkpoint's FP16 encoder-feature rounding.
        final_logit = self.fusion(text.half().float(), image.half().float(), None)
        roberta_logits = self.roberta(text)
        vit_logit = self.vit(image[:, 0]).squeeze(-1)
        return final_logit.sigmoid(), roberta_logits.softmax(-1)[:, 1], vit_logit.sigmoid()


def check_shared_encoder(shared, standalone, exclude=()):
    """Reuse encoder outputs only when the original checkpoint weights match."""
    shared_weights = shared.state_dict()
    standalone_weights = {k: v for k, v in standalone.state_dict().items() if k not in exclude}
    if shared_weights.keys() != standalone_weights.keys():
        raise RuntimeError("The standalone encoder has different parameters from the fusion encoder")
    for name, weights in shared_weights.items():
        if not torch.equal(weights, standalone_weights[name]):
            raise RuntimeError(f"The standalone encoder weight {name} differs from the fusion checkpoint")


def load_standalone_models():
    weights = ROOT / "models"
    files = ("final/roberta/model.safetensors", "final/vit/model.pt")
    if any(not (weights / file).is_file() for file in files):
        snapshot_download(
            MODEL_REPO, revision=MODEL_REVISION, local_dir=weights, token=False,
            allow_patterns=["final/roberta/*", "final/vit/*"],
        )
    roberta, vit = (load_model(name, scheme="final") for name in ("roberta", "vit"))
    for predictor in (roberta, vit):
        predictor.device = torch.device("cpu")
        predictor.net.cpu().eval()
    roberta.use_bf16 = False
    vit.workers = 0
    return roberta, vit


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


def export(module, inputs, labels, outputs, destination, fp16_weights=False):
    temp = destination.with_suffix(".fp32.onnx")
    path = temp if fp16_weights else destination
    print(f"Exporting {destination.name}", flush=True)
    with torch.no_grad():
        torch.onnx.export(module.eval(), inputs, path, input_names=labels, output_names=list(outputs),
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


def verify(model_dir, original, roberta, vit, samples):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    def session(name):
        return onnxruntime.InferenceSession(str(model_dir / f"{name}.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    text, vision, heads = (session(name) for name in ("title", "thumbnail", "heads"))
    rows = []
    for title, image in samples:
        image_input = load_image(image).unsqueeze(0).numpy()
        text_feature, = text.run(None, numpy_inputs(original.encoders.tokenizer, title))
        image_feature, = vision.run(None, {"pixels": image_input})
        results = heads.run(list(OUTPUTS), {"text": text_feature, "image": image_feature})
        expected = {
            "probability": float(original.predict([(title, image)])[0]),
            "roberta_probability": float(roberta.predict([clean_title(title)])[0]),
            "vit_probability": float(vit.predict([image])[0]),
        }
        actual = {name: float(result[0]) for name, result in zip(OUTPUTS, results)}
        for name, score in actual.items():
            reference = expected[name]
            if abs(reference - score) > 0.015 or (reference >= 0.5) != (score >= 0.5):
                raise RuntimeError(f"{name} diverged for {title!r}: {reference:.6f} vs {score:.6f}")
        rows.append({"title": title, "input": image.name, "original": expected, "onnx": actual})
        print(f"Verified {title!r}, {image.name}: {actual}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-image", type=Path, action="append", default=[])
    parser.add_argument("--heads-only", action="store_true", help="reuse the existing browser encoder files")
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)
    original = model()
    roberta, vit = load_standalone_models()
    check_shared_encoder(original.encoders.text, roberta.net.roberta)
    check_shared_encoder(original.encoders.vision, vit.net, exclude=("head.weight", "head.bias"))
    print("Verified that the standalone and fusion checkpoints share both encoders.", flush=True)
    if not args.heads_only:
        text = original.encoders.text
        text.config._attn_implementation = "eager"
        inputs = numpy_inputs(original.encoders.tokenizer, "Model verification")
        export(TitleEncoder(text), tuple(torch.from_numpy(x) for x in inputs.values()),
               list(inputs), ("features",), target / "title.onnx", fp16_weights=True)
        export(ThumbnailEncoder(original.encoders.vision), (torch.zeros(1, 3, SIZE, SIZE),),
               ["pixels"], ("features",), target / "thumbnail.onnx", fp16_weights=True)

    features = torch.zeros(1, 1, original.encoders.dim)
    export(PredictionHeads(original.head, roberta.net.classifier, vit.net.head),
           (features, features), ["text", "image"], OUTPUTS, target / "heads.onnx")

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
        results = verify(target, original, roberta, vit, samples)
        (target.parent / "verification.json").write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
