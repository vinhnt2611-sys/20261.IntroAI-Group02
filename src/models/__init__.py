"""
Every model, behind one interface (models/base.py): fit(train, val), predict(data), save, load.

The key is also the run name (models/<scheme>/<key>/) and the results file (results/<key>.csv),
named as in the report.

    key                          class (in models/)                                     input
    logistic_regression          logistic_regression.LogisticRegressionModel            title
    naive_bayes                  naive_bayes.NaiveBayesModel                            title
    decision_tree                decision_tree.DecisionTreeModel                        title
    random_forest                random_forest.RandomForestModel                        title
    linear_svm                   svm.LinearSVMModel                                     title
    rbf_svm                      svm.RbfSVMModel                                        title
    xgboost                      gradient_boosting.XGBoostModel                         title
    bilstm                       bilstm.LSTMModel                                       title
    roberta                      roberta.TransformerModel                               title
    vit                          vit.ViTModel                                           thumbnail
    roberta_vit_mlp              roberta_vit_mlp.MLPFusionModel                         both
    roberta_vit_cross_attention  roberta_vit_cross_attention.CrossAttentionFusionModel  both
    tfidf_vit                    tfidf_vit.TfidfViTFusionModel                          both

gradient_boosting.py is not named xgboost.py, so it cannot be mistaken for the xgboost
library, and the saved XGBoost runs (pickled with their module path) still load.

Classes are imported only when asked for (model_class), so training a
scikit-learn model doesn't load PyTorch.
"""

import importlib

REGISTRY = {
    "logistic_regression": ("models.logistic_regression", "LogisticRegressionModel", "logistic regression on title features"),
    "naive_bayes": ("models.naive_bayes", "NaiveBayesModel", "naive Bayes on title TF-IDF"),
    "decision_tree": ("models.decision_tree", "DecisionTreeModel", "a decision tree on title features"),
    "random_forest": ("models.random_forest", "RandomForestModel", "a random forest on title features"),
    "linear_svm": ("models.svm", "LinearSVMModel", "linear SVM on word + character TF-IDF"),
    "rbf_svm": ("models.svm", "RbfSVMModel", "RBF SVM on SVD + style features"),
    "xgboost": ("models.gradient_boosting", "XGBoostModel", "XGBoost on SVD + style features"),
    "bilstm": ("models.bilstm", "LSTMModel", "bidirectional LSTM on title tokens"),
    "roberta": ("models.roberta", "TransformerModel", "fine-tuned RoBERTa on titles"),
    "vit": ("models.vit", "ViTModel", "partly fine-tuned ViT-B/16 on thumbnails"),
    "roberta_vit_mlp": ("models.roberta_vit_mlp", "MLPFusionModel", "frozen RoBERTa + ViT CLS vectors with an MLP"),
    "roberta_vit_cross_attention": ("models.roberta_vit_cross_attention", "CrossAttentionFusionModel",
                                    "frozen RoBERTa + ViT tokens with bidirectional cross-attention"),
    "tfidf_vit": ("models.tfidf_vit", "TfidfViTFusionModel", "train-only TF-IDF + frozen ViT CLS with an MLP"),
}


def model_class(key):
    """The class registered under a key, e.g. model_class("logistic_regression")."""
    if key not in REGISTRY:
        raise KeyError(f"unknown model {key!r}; choose from {', '.join(REGISTRY)}")
    module, cls, _ = REGISTRY[key]
    return getattr(importlib.import_module(module), cls)


def class_from_path(path):
    """A class from "module:Class", as saved in run.json."""
    module, cls = path.split(":")
    return getattr(importlib.import_module(module), cls)
