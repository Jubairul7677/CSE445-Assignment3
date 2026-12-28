"""CSE 445 Assignment 3, Problem 2: machine-learning tools the agent can call.

Every tool returns a JSON string. Bad arguments raise exceptions on purpose:
the controller turns them into Observations so the LLM can correct itself.
"""
import copy
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATASETS = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}
MODELS = {
    "decision_tree": lambda: DecisionTreeClassifier(max_depth=4, random_state=SEED),
    "logistic_regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
    "svc": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf")),
}


def _load(name):
    name = str(name).lower().strip()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Options: {list(DATASETS)}")
    return name, DATASETS[name]()


def _model(model_type):
    key = str(model_type).lower().strip().replace(" ", "_").replace("-", "_")
    if key not in MODELS:
        raise ValueError(f"Unsupported model '{key}'. Options: {list(MODELS)}")
    return key, MODELS[key]()


def _folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def _split(data, test_size=0.2):
    return train_test_split(data.data, data.target, test_size=test_size,
                            random_state=SEED, stratify=data.target)


def _test_metrics(name, y_true, y_pred):
    out = {"test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4)}
    if name == "breast_cancer":  # class 0 is malignant in this dataset
        out["malignant_recall"] = round(float(recall_score(y_true, y_pred, pos_label=0)), 4)
    return out


# ---------------------------------------------------------------- baseline tools
def load_dataset_summary(dataset_name: str) -> str:
    """Summary statistics of a benchmark dataset."""
    name, data = _load(dataset_name)
    df = pd.DataFrame(data.data, columns=data.feature_names)
    return json.dumps({
        "dataset": name, "n_samples": len(df), "n_features": df.shape[1],
        "feature_names": list(data.feature_names),
        "class_counts": {str(n): int(c) for n, c in
                         zip(data.target_names, np.bincount(data.target))},
        "missing_values": int(df.isnull().sum().sum())})


def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Hold-out accuracy plus stratified 5-fold cross-validation."""
    name, data = _load(dataset_name)
    key, clf = _model(model_type)
    test_size = float(test_size)
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5")
    X_tr, X_te, y_tr, y_te = _split(data, test_size)
    clf.fit(X_tr, y_tr)
    cv = cross_val_score(MODELS[key](), data.data, data.target, cv=_folds())
    return json.dumps({"model": key, "dataset": name,
                       **_test_metrics(name, y_te, clf.predict(X_te)),
                       "cv_mean_accuracy": round(float(cv.mean()), 4),
                       "cv_std": round(float(cv.std(ddof=1)), 4)})


def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50,
                      lr: float = 0.01) -> str:
    """Baseline one-hidden-layer network without regularization."""
    name, data = _load(dataset_name)
    hidden_dim, epochs, lr = _check_training_args(hidden_dim, epochs, lr)
    torch.manual_seed(SEED)
    X_tr, X_te, y_tr, y_te = _split(data)
    scaler = StandardScaler().fit(X_tr)
    X, y = _tensors(scaler.transform(X_tr), y_tr)
    model = nn.Sequential(nn.Linear(X.shape[1], hidden_dim), nn.ReLU(),
                          nn.Linear(hidden_dim, len(data.target_names)))
    loss_fn, opt = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        loss = _train_step(model, opt, loss_fn, X, y)
    return json.dumps({"framework": "PyTorch", "model": "mlp", "dataset": name,
                       "hidden_dim": hidden_dim, "epochs": epochs,
                       "final_loss": round(loss, 4),
                       **_test_metrics(name, y_te, _predict(model, scaler.transform(X_te)))})


# ---------------------------------------------------------------- Task 2.2 tools
def hyperparameter_tuning(dataset_name: str, model_type: str = "svc") -> str:
    """GridSearchCV on the training split; the test split is only used at the end."""
    name, data = _load(dataset_name)
    key = str(model_type).lower().strip()
    if key == "svc":
        model = make_pipeline(StandardScaler(), SVC())
        grid = [{"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
                {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10],
                 "svc__gamma": ["scale", 0.01, 0.1]}]
    elif key == "decision_tree":
        model = DecisionTreeClassifier(random_state=SEED)
        grid = {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 6, None],
                "min_samples_split": [2, 5]}
    else:
        raise ValueError("model_type must be 'svc' or 'decision_tree'")
    X_tr, X_te, y_tr, y_te = _split(data)
    search = GridSearchCV(model, grid, cv=_folds(), scoring="accuracy", n_jobs=-1)
    search.fit(X_tr, y_tr)
    return json.dumps({"model": key, "dataset": name, "best_params": search.best_params_,
                       "best_cv_accuracy": round(float(search.best_score_), 4),
                       **_test_metrics(name, y_te, search.predict(X_te))})


def feature_reduction(dataset_name: str, method: str = "pca", n_components: int = 2) -> str:
    """PCA or forward sequential feature selection, each scored inside a pipeline."""
    name, data = _load(dataset_name)
    method, k = str(method).lower().strip(), int(n_components)
    total = data.data.shape[1]
    if not 1 <= k < total:
        raise ValueError(f"n_components must be between 1 and {total - 1} for {name}")
    if method == "pca":
        reducer = PCA(n_components=k, random_state=SEED)
    elif method == "sequential":
        reducer = SequentialFeatureSelector(LogisticRegression(max_iter=1000),
                                            n_features_to_select=k, cv=3, n_jobs=-1)
    else:
        raise ValueError("method must be 'pca' or 'sequential'")
    # Scaling and reduction are refitted in every fold, so no test data leaks in.
    pipe = make_pipeline(StandardScaler(), reducer, LogisticRegression(max_iter=1000))
    cv = cross_val_score(pipe, data.data, data.target, cv=_folds())
    full = cross_val_score(MODELS["logistic_regression"](), data.data, data.target, cv=_folds())
    pipe.fit(data.data, data.target)
    out = {"dataset": name, "method": method, "original_features": total, "reduced_features": k,
           "cv_mean_accuracy": round(float(cv.mean()), 4),
           "cv_std": round(float(cv.std(ddof=1)), 4),
           "all_features_cv_accuracy": round(float(full.mean()), 4)}
    if method == "pca":
        ratio = pipe[1].explained_variance_ratio_
        out["explained_variance_ratio"] = [round(float(v), 4) for v in ratio]
        out["total_explained_variance"] = round(float(ratio.sum()), 4)
    else:
        out["selected_features"] = [str(f) for f in
                                    np.array(data.feature_names)[pipe[1].get_support()]]
    return json.dumps(out)


class RegularizedMLP(nn.Module):
    """num_layers blocks of Linear -> BatchNorm1d -> ReLU -> Dropout, then a classifier."""

    def __init__(self, in_dim, hidden_dim, n_classes, num_layers=2, dropout=0.25):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        self.net = nn.Sequential(*layers, nn.Linear(in_dim, n_classes))

    def forward(self, x):
        return self.net(x)


def train_pytorch_regularized(dataset_name: str, hidden_dim: int = 32, num_layers: int = 2,
                              epochs: int = 100, lr: float = 0.01, dropout: float = 0.25,
                              scheduler: str = "plateau") -> str:
    """Regularized network with a 60/20/20 train/validation/test split."""
    name, data = _load(dataset_name)
    hidden_dim, epochs, lr = _check_training_args(hidden_dim, epochs, lr)
    num_layers, dropout = int(num_layers), float(dropout)
    if not 1 <= num_layers <= 5:
        raise ValueError("num_layers must be between 1 and 5")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be at least 0 and below 1")
    torch.manual_seed(SEED)
    X_rest, X_te, y_rest, y_te = _split(data)
    X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.25,
                                                random_state=SEED, stratify=y_rest)
    scaler = StandardScaler().fit(X_tr)
    X, y = _tensors(scaler.transform(X_tr), y_tr)
    Xv, yv = _tensors(scaler.transform(X_val), y_val)
    model = RegularizedMLP(X.shape[1], hidden_dim, len(data.target_names), num_layers, dropout)
    loss_fn, opt = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=lr)
    kind = str(scheduler).lower().strip()
    if kind == "plateau":
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    elif kind == "step":
        sched = optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.5)
    elif kind == "cosine":
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    else:
        raise ValueError("scheduler must be 'plateau', 'step' or 'cosine'")
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        train_loss = _train_step(model, opt, loss_fn, X, y)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"NaN/Inf validation loss with lr={lr}; use a smaller lr")
        sched.step(val_loss) if kind == "plateau" else sched.step()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    val_acc = accuracy_score(y_val, _predict(model, scaler.transform(X_val)))
    return json.dumps({"framework": "PyTorch", "model": "regularized_mlp", "dataset": name,
                       "hidden_dim": hidden_dim, "num_layers": num_layers, "epochs": epochs,
                       "best_epoch": best_epoch, "dropout": dropout, "scheduler": kind,
                       "final_lr": opt.param_groups[0]["lr"],
                       "final_train_loss": round(train_loss, 4),
                       "best_val_loss": round(best_loss, 4),
                       "val_accuracy": round(float(val_acc), 4),
                       **_test_metrics(name, y_te, _predict(model, scaler.transform(X_te)))})


# ---------------------------------------------------------------- PyTorch helpers
def _check_training_args(hidden_dim, epochs, lr):
    hidden_dim, epochs, lr = int(hidden_dim), int(epochs), float(lr)
    if hidden_dim < 1 or epochs < 1:
        raise ValueError("hidden_dim and epochs must be at least 1")
    if not lr > 0:
        raise ValueError("lr must be a positive number")
    return hidden_dim, epochs, lr


def _tensors(X, y):
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def _train_step(model, opt, loss_fn, X, y):
    model.train()
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    if not torch.isfinite(loss):
        raise FloatingPointError("NaN/Inf training loss; use a smaller lr such as 0.01")
    loss.backward()
    opt.step()
    return loss.item()


def _predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).argmax(dim=1).numpy()


AVAILABLE_TOOLS = {f.__name__: f for f in (
    load_dataset_summary, train_sklearn_model, train_pytorch_mlp,
    hyperparameter_tuning, feature_reduction, train_pytorch_regularized)}
