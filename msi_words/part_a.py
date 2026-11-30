"""Part A: what MSI shares with three pathology foundation models.

agreement   How much the models agree with each other, on the training sample.
            Linear CKA between raw embeddings (patient bootstrap), and ARI between direct
            k-means partitions of their processed features (5 replicates, each with its own
            pixel sample and seed; every study pixel assigned to its nearest centre).
features    MSI -> each model's embedding (raw and processed), ridge and MLP, and ridge from
            each other model's in-fold PCA as reference. Scores on the held-out patients:
            R2 over all dimensions, after removing slide means, on slide means, on the top 10
            target PCs, linear CKA.
clusters    MSI -> five clusterings (each model, joint, consensus) at k = 3..40, each a
            direct k-means refitted inside the fold on the training patients; softmax and
            MLP; softmax from another model's PCs as reference. Balanced accuracy, AMI, ...

Folds: patient-grouped 5-fold CV repeated 3 times (seed + repeat); inside fold f of
repeat r, every seed is PARAMS.seed + 100 r + f.

results/part_a/{agreement,features,clusters}/
"""

import pickle
import time
from itertools import combinations, product

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import cohort, config
from .config import CLUSTERINGS, JOINT, MODELS, PARAMS
from .learn import (TUNE_K, Pca, choose_alpha, choose_decay, cluster_scores, inner_groups, kmeans,
                    patient_folds, predict_in_batches, ridge_fit, softmax_fit, standardise, torch_device,
                    total_r2, train_mlp)
from .preprocess import global_sample, load_sample

N_PC_SCORES = 10
CKA_BOOTSTRAP = 500


def out_dir(*parts):
    path = config.results("part_a", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def bootstrap_ci(values, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def folds(patients):
    """(repeat, fold, train rows, test rows, seed) of the 15 outer folds on the sample."""
    for rep in range(PARAMS.n_repeats):
        fold = patient_folds(patients, PARAMS.n_folds, PARAMS.seed + rep)
        for f in range(PARAMS.n_folds):
            yield rep, f, np.flatnonzero(fold != f), np.flatnonzero(fold == f), PARAMS.seed + 100 * rep + f


# =========================================================================== agreement

class SlideStats:
    """Per-slide statistics from which the CKA of any patient resample follows exactly.

    With A_s = X_s'Y_s centred within slide s, slide means m_s, sizes n_s and resample
    weights w_s, the cohort-centred cross-covariance is
        C(w) = sum_s w_s A_s + sum_t c_t (ma_t - ma)(mb_t - mb)',  c_t = w_t n_t,
    whose squared norm needs only (n_slides x n_slides [x n_slides]) quantities.
    """

    def __init__(self, reps, slide_of_row, n_slides):
        import torch
        self.torch = torch
        _, dev = torch_device()
        self.n = np.bincount(slide_of_row, minlength=n_slides).astype(float)
        self.bounds = np.r_[0, np.cumsum(self.n).astype(int)]
        self.centred, self.means, self.parts = {}, {}, {}
        for name, x in reps.items():
            x = torch.from_numpy(x).to(dev)
            means = torch.stack([x[a:b].mean(0) for a, b in zip(self.bounds[:-1], self.bounds[1:])])
            self.means[name] = means
            self.centred[name] = x - torch.repeat_interleave(means, torch.from_numpy(self.n).long().to(dev), dim=0)

    def pair(self, a, b):
        if (a, b) not in self.parts:
            torch = self.torch
            xa, xb, ma, mb = self.centred[a], self.centred[b], self.means[a], self.means[b]
            A = torch.stack([xa[lo:hi].T @ xb[lo:hi] for lo, hi in zip(self.bounds[:-1], self.bounds[1:])])
            Q = torch.matmul(torch.matmul(ma, A), mb.T)     # Q[s,t,u] = ma_t' A_s mb_u
            flat = A.flatten(1)
            G = flat @ flat.T
            del A, flat
            torch.cuda.empty_cache()
            self.parts[(a, b)] = (G.double().cpu().numpy(), Q.double().cpu().numpy())
        return self.parts[(a, b)]

    def mean_gram(self, a):
        m = self.means[a]
        return (m @ m.T).double().cpu().numpy()

    def squared_norm(self, a, b, w):
        """||C(w)||_F^2 for slide weights w."""
        G, Q = self.pair(a, b)
        c = w * self.n
        alpha = c / c.sum()
        within = w @ G @ w
        diag = np.einsum("stt->st", Q)
        cross = diag - np.einsum("u,sut->st", alpha, Q) - np.einsum("u,stu->st", alpha, Q) \
            + np.einsum("u,v,suv->s", alpha, alpha, Q)[:, None]
        inner = w @ (cross @ c)

        def centre(K):
            k_alpha = K @ alpha
            return K - k_alpha[None, :] - k_alpha[:, None] + alpha @ k_alpha
        between = c @ (centre(self.mean_gram(a)) * centre(self.mean_gram(b))) @ c
        return within + 2 * inner + between

    def cka(self, a, b, w):
        return self.squared_norm(a, b, w) / np.sqrt(self.squared_norm(a, a, w) * self.squared_norm(b, b, w))


def cka():
    """Linear CKA between the raw (L2-normalised) embeddings of the sample, 95% patient
    bootstrap CI (500 resamples)."""
    data = load_sample()
    slides = list(dict.fromkeys(data["slide"]))
    slide_of_row = pd.Categorical(data["slide"], categories=slides).codes
    patients = np.array([data["patient"][data["slide"] == s][0] for s in slides])
    unique = np.unique(patients)
    rng = np.random.default_rng(PARAMS.seed)
    weights = [np.ones(len(slides))]
    for _ in range(CKA_BOOTSTRAP):
        drawn = rng.choice(unique, len(unique))
        weights.append(np.array([(drawn == p).sum() for p in patients], float))
    stats = SlideStats({m: data[f"{m}_raw"] for m in MODELS}, slide_of_row, len(slides))
    rows = []
    for a, b in combinations(MODELS, 2):
        values = np.array([stats.cka(a, b, w) for w in weights])
        lo, hi = np.percentile(values[1:], [2.5, 97.5])
        rows.append({"a": a, "b": b, "cka": values[0], "ci_low": lo, "ci_high": hi})
        print(f"  CKA {a}-{b}: {values[0]:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out_dir("agreement") / "cka.csv", index=False)
    return table


def cluster_agreement():
    """ARI between direct k-means partitions of the cohort features, on all study pixels."""
    counts = cohort.slide_pixel_counts(cohort.load_slides())
    labels = {}
    for model in MODELS:
        scores = np.load(config.work("features", f"{model}.npz"))["scores"]
        for rep in range(PARAMS.n_replicates):
            seed = PARAMS.seed + rep
            sample = global_sample(counts, seed=seed)
            for k in PARAMS.ks:
                labels[model, rep, k] = predict_in_batches(kmeans(scores[sample], k, seed), scores).astype(np.int16)
        print(f"  {model}: direct k-means done", flush=True)
    rows = []
    reps = range(PARAMS.n_replicates)
    for k in PARAMS.ks:
        for a, b in combinations(MODELS, 2):
            for i, j in product(reps, reps):
                rows.append(dict(kind="between", pair=f"{a}-{b}", k=k,
                                 ari=adjusted_rand_score(labels[a, i, k], labels[b, j, k])))
        for m in MODELS:
            for i, j in combinations(reps, 2):
                rows.append(dict(kind="refit", pair=m, k=k, ari=adjusted_rand_score(labels[m, i, k], labels[m, j, k])))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir("agreement") / "cluster_ari.csv", index=False)
    summary = table.groupby(["kind", "pair", "k"]).ari.agg(["mean", "min", "max"]).round(3).reset_index()
    summary.to_csv(out_dir("agreement") / "cluster_ari_summary.csv", index=False)
    print(summary.to_string(), flush=True)
    return summary


# =========================================================================== features

def in_fold_scores(data, train, test):
    """Each model's processed features on its training-patient PCA (30, total variance 1),
    and the joint scores (the three stacked, PCA 30): model -> [train, test]."""
    scores = {}
    for model in MODELS:
        pca = Pca(data[model][train], PARAMS.n_pcs)
        scale = np.sqrt(float(pca.values.sum()))
        scores[model] = [(pca(data[model][idx]) / scale).cpu().numpy() for idx in (train, test)]
    stacked = [np.hstack([scores[m][i] for m in MODELS]) for i in (0, 1)]
    pca = Pca(stacked[0], PARAMS.n_pcs)
    scale = np.sqrt(float(pca.values.sum()))
    scores[JOINT] = [(pca(s) / scale).cpu().numpy() for s in stacked]
    return scores


def feature_scores(Y, P, train_mean, slides, pca):
    torch, dev = torch_device()
    codes = torch.as_tensor(pd.factorize(slides)[0], device=dev)
    n_slides = int(codes.max()) + 1

    def slide_means(A):
        sums = torch.zeros(n_slides, A.shape[1], device=dev).index_add_(0, codes, A)
        return sums / torch.bincount(codes, minlength=n_slides)[:, None]
    my, mp = slide_means(Y), slide_means(P)
    within_y, within_p = Y - my[codes], P - mp[codes]
    counts = torch.bincount(codes, minlength=n_slides)[:, None].float()
    out = {"r2": total_r2(Y, P, train_mean),
           "r2_within": 1 - float(((within_y - within_p) ** 2).sum() / (within_y ** 2).sum()),
           "r2_slide": 1 - float((counts * (my - mp) ** 2).sum() / (counts * (my - train_mean) ** 2).sum())}
    ty, tp = pca(Y)[:, :N_PC_SCORES], pca(P)[:, :N_PC_SCORES]
    for j in range(N_PC_SCORES):
        out[f"r2_pc{j + 1}"] = 1 - float(((ty[:, j] - tp[:, j]) ** 2).sum() / (ty[:, j] ** 2).sum())
    Yc, Pc = Y - Y.mean(0), P - P.mean(0)
    out["cka"] = float((Yc.T @ Pc).norm() ** 2 / ((Yc.T @ Yc).norm() * (Pc.T @ Pc).norm()))
    return out


def per_patient_sums(Y, P, train_mean, patients):
    torch, dev = torch_device()
    rows = []
    for p in np.unique(patients):
        m = torch.as_tensor(np.flatnonzero(patients == p), device=dev)
        rows.append({"patient": p, "sse": float(((Y[m] - P[m]) ** 2).sum()),
                     "sst": float(((Y[m] - train_mean) ** 2).sum())})
    return rows


def features_fold(data, fold_id, train, test, seed):
    torch, dev = torch_device()
    t0 = time.time()
    slides, patients = data["slide"], data["patient"]
    inner = inner_groups(patients[train], seed)
    msi_pca = Pca(data["msi"][train], PARAMS.msi_pcs)
    Ztr, Zte = standardise(msi_pca(data["msi"][train]), msi_pca(data["msi"][test]))
    wsi = in_fold_scores(data, train, test)
    wsi_inputs = {m: standardise(*(torch.as_tensor(s, device=dev) for s in wsi[m])) for m in MODELS}
    out = {"features": [], "patients": []}
    for model in MODELS:
        for version in ("raw", "processed"):
            block = f"{model}_raw" if version == "raw" else model
            Ytr = torch.as_tensor(data[block][train], device=dev)
            Yte = torch.as_tensor(data[block][test], device=dev)
            pca = Pca(data[block][train], N_PC_SCORES)
            mean = Ytr.mean(0)
            alpha = choose_alpha(Ztr, Ytr, inner)
            fits = {("msi", "ridge"): ridge_fit(Ztr, Ytr, alpha)(Zte),
                    ("msi", "mlp"): train_mlp(Ztr, Ytr, Ytr.shape[1], seed=seed)(Zte)}
            for other in MODELS:
                if other != model:
                    Xtr, Xte = wsi_inputs[other]
                    fits[(other, "ridge")] = ridge_fit(Xtr, Ytr, choose_alpha(Xtr, Ytr, inner))(Xte)
            for (source, method), P in fits.items():
                info = {**fold_id, "target": model, "version": version, "input": source, "method": method}
                out["features"].append({**info, **feature_scores(Yte, P, mean, slides[test], pca)})
                out["patients"] += [{**info, **r} for r in per_patient_sums(Yte, P, mean, patients[test])]
            del Ytr, Yte, fits
            torch.cuda.empty_cache()
        print(f"    {model} features done ({time.time() - t0:.0f}s)", flush=True)
    return out


def features():
    fold_dir = out_dir("features", "folds")
    data = load_sample()
    results = []
    for rep, f, train, test, seed in folds(data["patient"]):
        path = fold_dir / f"r{rep}_f{f}.pkl"
        if not path.exists():
            print(f"  features: repeat {rep} fold {f}", flush=True)
            res = features_fold(data, {"repeat": rep, "fold": f}, train, test, seed)
            pickle.dump(res, open(path, "wb"))
        results.append(pickle.load(open(path, "rb")))
    scores = pd.DataFrame([r for res in results for r in res["features"]])
    patients = pd.DataFrame([r for res in results for r in res["patients"]])
    scores.round(4).to_csv(out_dir("features") / "feature_scores.csv", index=False)
    keys = ["target", "version", "input", "method"]
    metrics = ["r2", "r2_within", "r2_slide", "cka"] + [f"r2_pc{j + 1}" for j in range(N_PC_SCORES)]
    summary = scores.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    rows = []
    for key, g in patients.groupby(keys):               # R2 pooled per patient, patient bootstrap
        per = g.groupby("patient")[["sse", "sst"]].sum()
        draws = np.random.default_rng(0).integers(0, len(per), (2000, len(per)))
        r2 = 1 - per.sse.values[draws].sum(1) / per.sst.values[draws].sum(1)
        rows.append(dict(zip(keys, key), r2_ci_low=np.percentile(r2, 2.5), r2_ci_high=np.percentile(r2, 97.5)))
    summary = summary.join(pd.DataFrame(rows).set_index(keys)).reset_index()
    summary.round(4).to_csv(out_dir("features") / "feature_summary.csv", index=False)
    return summary


# =========================================================================== clusters

def _one_hot(labels, k):
    out = np.zeros((len(labels), k), np.float32)
    out[np.arange(len(labels)), labels] = 1
    return out


def cluster_targets(data, train, test, seed):
    """name -> k -> [train labels, test labels], fitted on the training patients;
    and the in-fold PCA scores of each model (the H&E reference inputs)."""
    scores = in_fold_scores(data, train, test)

    def fit(train_x, test_x, k):
        fitted = kmeans(train_x, k, seed)
        return [predict_in_batches(fitted, s) for s in (train_x, test_x)]
    ks = sorted(set(PARAMS.ks) | set(PARAMS.consensus_cuts))
    labels = {name: {k: fit(*scores[name], k) for k in ks} for name in MODELS + (JOINT,)}
    cuts = PARAMS.consensus_cuts
    vectors = [np.hstack([_one_hot(labels[m][c][i], c) for m in MODELS for c in cuts]) / np.sqrt(len(cuts))
               for i in (0, 1)]
    labels["consensus"] = {k: fit(*vectors, k) for k in PARAMS.ks}
    return {n: {k: labels[n][k] for k in PARAMS.ks} for n in CLUSTERINGS}, scores


def clusters_fold(data, fold_id, train, test, seed):
    torch, dev = torch_device()
    t0 = time.time()
    patients = data["patient"]
    inner = inner_groups(patients[train], seed)
    msi_pca = Pca(data["msi"][train], PARAMS.msi_pcs)
    Ztr, Zte = standardise(msi_pca(data["msi"][train]), msi_pca(data["msi"][test]))
    labels, wsi = cluster_targets(data, train, test, seed)
    wsi_inputs = {m: standardise(*(torch.as_tensor(s, device=dev) for s in wsi[m])) for m in MODELS}
    rows, per_patient = [], []
    for name in CLUSTERINGS:
        decay = choose_decay(Ztr, torch.as_tensor(labels[name][TUNE_K][0], device=dev), TUNE_K, inner)
        for k in PARAMS.ks:
            ytr, yte = labels[name][k]
            ytr_t = torch.as_tensor(ytr, device=dev)
            preds = {("msi", "softmax"): softmax_fit(Ztr, ytr_t, k, decay)(Zte),
                     ("msi", "mlp"): train_mlp(Ztr, ytr_t, k, classes=k, seed=seed)(Zte)}
            for other in MODELS:
                if other != name:
                    Xtr, Xte = wsi_inputs[other]
                    preds[(other, "softmax")] = softmax_fit(Xtr, ytr_t, k, 1e-4)(Xte)
            for (source, method), p in preds.items():
                p = p.cpu().numpy()
                info = {**fold_id, "target": name, "k": k, "input": source, "method": method}
                rows.append({**info, **cluster_scores(yte, p)})
                for pat in np.unique(patients[test]):
                    m = patients[test] == pat
                    per_patient.append({**info, "patient": pat,
                                        "balanced_accuracy": cluster_scores(yte[m], p[m])["balanced_accuracy"]})
        print(f"    {name} done ({time.time() - t0:.0f}s)", flush=True)
    return {"clusters": rows, "patients": per_patient}


def clusters():
    fold_dir = out_dir("clusters", "folds")
    data = load_sample()
    results = []
    for rep, f, train, test, seed in folds(data["patient"]):
        path = fold_dir / f"r{rep}_f{f}.pkl"
        if not path.exists():
            print(f"  clusters: repeat {rep} fold {f}", flush=True)
            res = clusters_fold(data, {"repeat": rep, "fold": f}, train, test, seed)
            pickle.dump(res, open(path, "wb"))
        results.append(pickle.load(open(path, "rb")))
    scores = pd.DataFrame([r for res in results for r in res["clusters"]])
    patients = pd.DataFrame([r for res in results for r in res["patients"]])
    scores.round(4).to_csv(out_dir("clusters") / "cluster_scores.csv", index=False)
    keys = ["target", "k", "input", "method"]
    metrics = ["balanced_accuracy", "macro_f1", "kappa", "ari", "ami"]
    summary = scores.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary["chance_balanced_accuracy"] = 1 / summary.index.get_level_values("k")
    ci = []
    for key, g in patients.groupby(keys):
        lo, hi = bootstrap_ci(g.groupby("patient").balanced_accuracy.mean().values)
        ci.append(dict(zip(keys, key), patient_bacc_ci_low=lo, patient_bacc_ci_high=hi))
    summary = summary.join(pd.DataFrame(ci).set_index(keys)).reset_index()
    summary.round(4).to_csv(out_dir("clusters") / "cluster_summary.csv", index=False)
    # headline: MSI = the better of softmax and MLP; H&E = the other model with the best AMI
    msi = (summary[summary.input == "msi"].sort_values("balanced_accuracy_mean")
           .groupby(["target", "k"]).last()[["balanced_accuracy_mean", "ami_mean", "kappa_mean", "ari_mean"]])
    he = (summary[summary.input != "msi"].sort_values("ami_mean")
          .groupby(["target", "k"]).last()[["balanced_accuracy_mean", "ami_mean"]])
    headline = msi.join(he, rsuffix="_he")
    headline["ami_ratio"] = headline.ami_mean / headline.ami_mean_he
    headline.round(4).reset_index().to_csv(out_dir("clusters") / "headline.csv", index=False)
    print(headline.round(3).to_string(), flush=True)
    return headline


def run():
    cka()
    cluster_agreement()
    features()
    clusters()
