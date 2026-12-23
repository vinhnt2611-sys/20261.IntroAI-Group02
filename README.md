# Clickbait detection for YouTube videos from titles and thumbnails

IT3160E Introduction to Artificial Intelligence, Group 2. Models are evaluated on YTClickbait21K
(Islam et al., 2026, arXiv:2606.14780; `data/raw.csv` is its annotation file) with channel-grouped
5-fold cross-validation, so every test channel is unseen in training.
The write-up is `report/Report.pdf`, with the slides in `report/Slides.pdf`.

## Layout

```
data/              raw.csv (raw annotations) and dataset.csv (cleaned, with folds)
notebooks/         demo.ipynb: try every final model on a YouTube link (Colab-ready)
report/            Report.pdf and Slides.pdf
results/           <model>.csv: the scores of every round of every model
src/
  prepare.py       data/raw.csv -> data/dataset.csv (cleaning, folds, random split)
  download_thumbnails.py  the thumbnails of dataset.csv into data/Thumbnail/
  train.py         train one model on the channel folds or the random split
  run_all.py       train every model in turn
  late_fusion.py   late fusion (mean / stacking) of saved predictions
  compare_fusion.py  print the late- and feature-fusion results side by side
  predict.py       score new titles / thumbnails with saved models
  models/          one module per model, behind the interface in models/base.py
  utils/           data, text, features, evaluation, results and the fold loop
```

Not in the repository, and only needed to train models (the demo needs none of them):

- the thumbnails, for the ViT and the fusion models: `src/download_thumbnails.py` downloads them
  from YouTube into `data/Thumbnail/`. YouTube may serve slightly different files than when the
  dataset was made, and removed videos have none, so retrained image models can differ a little.
- the GloVe vectors, for the BiLSTM: download [glove.6B.zip](https://nlp.stanford.edu/data/glove.6B.zip)
  and extract `glove.6B.300d.txt` into `data/vectors/`.
- the trained models: training saves them to `models/<scheme>/<model>/` and their predictions to
  `results/predictions/`. The final models are on Hugging Face
  ([aoimiya/clickbait-models](https://huggingface.co/aoimiya/clickbait-models)); the demo downloads them.

The pretrained RoBERTa and ViT weights are downloaded automatically the first time they are used.

Every model has one name, used for its run folder in `models/`, its results in `results/` and,
for the trained models, its `src/train.py` key and source file in `src/models/`:

| Report | Name |
|---|---|
| Logistic regression, Naive Bayes | `logistic_regression`, `naive_bayes` |
| Decision tree, Random forest, Linear SVM, RBF SVM, XGBoost | `decision_tree`, `random_forest`, `linear_svm`, `rbf_svm`, `xgboost` |
| BiLSTM, RoBERTa-base, ViT-B/16 | `bilstm`, `roberta`, `vit` |
| RoBERTa + ViT (mean / stack) | `roberta_vit_mean`, `roberta_vit_stack` (in `results/late_fusion.csv`) |
| RoBERTa + ViT (MLP), RoBERTa + ViT (cross-attention) | `roberta_vit_mlp`, `roberta_vit_cross_attention` |
| TF-IDF + ViT | `tfidf_vit` |

Two source files are exceptions: the SVMs share `svm.py`, and XGBoost is in `gradient_boosting.py`,
so it can't be confused with the `xgboost` library and its saved runs still load.

## Browser demo

The web app in [demo/](demo/README.md) runs the final RoBERTa + ViT (MLP) checkpoint.
It accepts a YouTube video URL or a title and thumbnail.

[Open the public browser demo](https://thanhvinh2611-introai-clickbait.static.hf.space/).
It runs the checkpoint in the visitor's browser. The first run downloads about 420 MB of model weights.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage (from the project root)

```powershell
.\.venv\Scripts\python.exe src/prepare.py                 # build data/dataset.csv
.\.venv\Scripts\python.exe src/download_thumbnails.py     # thumbnails, for the image models
.\.venv\Scripts\python.exe src/train.py logistic_regression  # one model; -h lists its options
.\.venv\Scripts\python.exe src/run_all.py                 # every model
.\.venv\Scripts\python.exe src/late_fusion.py             # late fusion of saved predictions
.\.venv\Scripts\python.exe src/predict.py --list          # saved runs
```
