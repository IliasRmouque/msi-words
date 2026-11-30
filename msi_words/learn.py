"""Folds, PCA, predictors and k-means shared by every analysis (torch, GPU when available).

Everything learnt is fitted on the training patients of a fold only. Hyperparameters
(ridge alpha, softmax penalty) are chosen by an inner 3-fold patient-grouped CV.
"""

import numpy as np
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score)

from .config import PARAMS

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10)       # ridge, on standardised inputs, times n
DECAYS = (1e-5, 1e-4, 1e-3, 1e-2)              # softmax L2 penalty
TUNE_K = 10                                     # softmax penalty chosen at this k, used for all


def torch_device():
    import torch
    return torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- folds

def patient_folds(patients, n_folds, seed):
    """Patients shuffled and cut into n_folds near-equal groups: fold index per row."""
    unique = np.array(sorted(set(patients)))
    order = np.random.default_rng(seed).permutation(unique)
    fold_of = {p: i for i, group in enumerate(np.array_split(order, n_folds)) for p in group}
    return np.array([fold_of[p] for p in patients])


def inner_groups(patients, seed):
    return patient_folds(patients, PARAMS.n_inner, seed)


# --------------------------------------------------------------------------- linear algebra

class Pca:
    """PCA of the training rows (covariance eigendecomposition, float64 accumulation)."""

    def __init__(self, X, n):
        torch, dev = torch_device()
        X = torch.as_tensor(X, device=dev)
        self.mean = X.mean(0)
        cov = torch.zeros(X.shape[1], X.shape[1], device=dev, dtype=torch.float64)
        for i in range(0, len(X), 50_000):
            c = (X[i:i + 50_000] - self.mean).double()
            cov += c.T @ c
        values, vectors = torch.linalg.eigh(cov / (len(X) - 1))
        self.values = values.flip(0)[:n].float()
        self.components = vectors.flip(1)[:, :n].float()
        self.total = float(values.sum())

    def __call__(self, X):
        torch, dev = torch_device()
        return (torch.as_tensor(X, device=dev) - self.mean) @ self.components


def standardise(train, test):
    mean, sd = train.mean(0), train.std(0).clamp_min(1e-6)
    return (train - mean) / sd, (test - mean) / sd


def ridge_fit(Z, Y, alpha):
    """Ridge with intercept; alpha is per training row."""
    torch, _ = torch_device()
    zm, ym = Z.mean(0), Y.mean(0)
    Zc = Z - zm
    G = Zc.T @ Zc + alpha * len(Z) * torch.eye(Z.shape[1], device=Z.device)
    W = torch.linalg.solve(G, Zc.T @ (Y - ym))
    return lambda X: (X - zm) @ W + ym


def total_r2(Y, P, mean):
    return 1 - float(((Y - P) ** 2).sum() / ((Y - mean) ** 2).sum())


def choose_alpha(Z, Y, groups):
    scores = np.zeros(len(ALPHAS))
    for g in range(PARAMS.n_inner):
        tr, va = groups != g, groups == g
        for i, a in enumerate(ALPHAS):
            scores[i] += total_r2(Y[va], ridge_fit(Z[tr], Y[tr], a)(Z[va]), Y[tr].mean(0))
    return ALPHAS[int(scores.argmax())]


# --------------------------------------------------------------------------- networks

def mlp(torch, n_in, n_out):
    """Two hidden layers of 512, GELU, dropout 0.2."""
    return torch.nn.Sequential(
        torch.nn.Linear(n_in, 512), torch.nn.GELU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(512, n_out))


def train_mlp(Z, target, n_out, classes=None, epochs=30, batch=1024, seed=0):
    """Regression on the target divided by its total s.d.; or class-balanced cross-entropy.
    AdamW, one-cycle schedule."""
    torch, dev = torch_device()
    torch.manual_seed(seed)
    net = mlp(torch, Z.shape[1], n_out).to(dev)
    if classes is None:
        mean, scale = target.mean(0), target.std(0).pow(2).sum().sqrt()
        y = (target - mean) / scale
        loss_fn = torch.nn.MSELoss()
    else:
        y = target
        counts = torch.bincount(target, minlength=classes).float()
        weight = torch.where(counts > 0, counts.sum() / (classes * counts.clamp_min(1)), torch.zeros_like(counts))
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    steps = epochs * ((len(Z) + batch - 1) // batch)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(Z), device=dev, generator=gen)
        for i in range(0, len(Z), batch):
            idx = order[i:i + batch]
            loss = loss_fn(net(Z[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    net.eval()

    def predict(X):
        with torch.no_grad():
            out = torch.cat([net(X[i:i + 50_000]) for i in range(0, len(X), 50_000)])
        return out * scale + mean if classes is None else out.argmax(1)
    return predict


def softmax_fit(Z, y, k, decay, iterations=150):
    """Multinomial logistic regression, class-balanced, L2 penalty `decay` (L-BFGS)."""
    torch, dev = torch_device()
    W = torch.zeros(Z.shape[1], k, device=dev, requires_grad=True)
    b = torch.zeros(k, device=dev, requires_grad=True)
    counts = torch.bincount(y, minlength=k).float()
    weight = torch.where(counts > 0, counts.sum() / (k * counts.clamp_min(1)), torch.zeros_like(counts))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iterations, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(Z @ W + b, y) + decay * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    W, b = W.detach(), b.detach()
    return lambda X: (X @ W + b).argmax(1)


def choose_decay(Z, y, k, groups):
    scores = np.zeros(len(DECAYS))
    for g in range(PARAMS.n_inner):
        tr, va = groups != g, groups == g
        for i, d in enumerate(DECAYS):
            p = softmax_fit(Z[tr], y[tr], k, d)(Z[va])
            scores[i] += balanced_accuracy_score(y[va].cpu().numpy(), p.cpu().numpy())
    return DECAYS[int(scores.argmax())]


# --------------------------------------------------------------------------- clustering

def kmeans(train, k, seed, n_init=PARAMS.kmeans_n_init):
    """k-means++ with n_init restarts: cuML on the GPU when installed, scikit-learn otherwise.
    (The study ran cuML for the agreement analysis and scikit-learn inside the folds.)"""
    train = np.ascontiguousarray(train, dtype=np.float32)
    try:
        from cuml.cluster import KMeans
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed, init="k-means++", output_type="numpy")
    except ImportError:
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    return model.fit(train)


def predict_in_batches(model, scores, batch=500_000):
    scores = np.ascontiguousarray(scores, dtype=np.float32)
    out = [model.predict(scores[i:i + batch]) for i in range(0, len(scores), batch)]
    return np.concatenate([np.asarray(o.get() if hasattr(o, "get") else o).astype(int) for o in out])


def cluster_scores(y, p):
    return {"balanced_accuracy": balanced_accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro", labels=np.unique(y)),
            "kappa": cohen_kappa_score(y, p), "ari": adjusted_rand_score(y, p),
            "ami": adjusted_mutual_info_score(y, p)}
