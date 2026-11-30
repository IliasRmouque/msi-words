"""Part B: bind MSI to CONCH's image-text space, then query it with text.

CONCH stays frozen. An MSI encoder f is trained, on (MSI pixel, H&E tile) pairs of the
training patients, so that f(MSI) lands on the tile's CONCH image embedding in the
image-text space (stored embedding @ proj_contrast, L2-normalised). No label or text is
used in training: any MSI-text link is inherited through the H&E image (ImageBind).

Input     smoothed sqrt(TIC) MSI -> PCA 100 (training patients) -> standardised
Encoders  ridge    linear map, squared error, alpha by inner patient-grouped CV
          cosine   MLP (2 x 512, GELU, dropout 0.2), loss 1 - cos(f(x), t)
          clip     same MLP, symmetric InfoNCE against the batch's tiles (InfoNCE in the paper)
Baseline  supervised: same MLP, class-balanced cross-entropy on the annotation (NTL/CCA/HCC)
Folds     patient-grouped 5-fold (repeat 0 of Part A). Each fold's encoders are applied to
          every study pixel of its test patients (unsmoothed spectra -> PCA -> Gaussian
          smoothing in PC space, which commutes with the PCA), so all pixels get an
          out-of-fold MSI embedding.
Queries   12 classes (prompts.CLASSES); score = cosine with the class embedding, centred
          per class over the cohort; the same for the H&E embedding and each MSI encoder.
Tasks     3-class balanced accuracy (normal liver / CCA / HCC prompts vs NTL / CCA / HCC);
          within-slide AUC of s(HCC) - s(CCA) on slides with >= 200 px of each, and of
          max(s(CCA), s(HCC)) - s(normal liver) for tumour vs NTL; per-class and
          open-vocabulary MSI-H&E correlation inside slides.
Extras    95% patient-bootstrap CIs (2000 resamples) and paired differences;
          leave-one-campaign-out (LOCO); centring on training patients only;
          `--space plip` repeats everything with PLIP.

results/part_b_<space>/  (loco/ inside)
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from . import cohort, config, prompts
from .annotations import CLASS_NAMES
from .config import PARAMS
from .encode import embedding_path
from .learn import Pca, choose_alpha, inner_groups, mlp, patient_folds, ridge_fit, torch_device
from .preprocess import gaussian_smooth, load_pixels, load_sample, sample_dir

SPACES = {"conch": "CONCH", "plip": "PLIP"}
ENCODERS = ("ridge", "cosine", "clip")
SUPERVISED = "MSI supervised (annotation)"
MAP_CLASSES = ("normal liver", "HCC", "CCA", "fibrous stroma", "inflammation", "steatosis")
SPACE = "conch"


def use_space(space):
    global SPACE
    SPACE = space


def he_name():
    return f"H&E ({SPACES[SPACE]} image)"


def out_dir(*parts):
    path = config.results(f"part_b_{SPACE}", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- image-text space

def _text_conch(model, phrasings_list):
    import torch
    from conch.open_clip_custom import get_tokenizer, tokenize
    tokenizer = get_tokenizer()
    out = []
    with torch.inference_mode():
        for phrasings in phrasings_list:
            texts = [t.replace("CLASSNAME", p) for p in phrasings for t in prompts.TEMPLATES]
            embedded = model.encode_text(tokenize(tokenizer, texts).cuda(), normalize=True)
            mean = embedded.mean(0)
            out.append((mean / mean.norm()).float().cpu().numpy())
    return np.stack(out)


def _text_plip(model, tokenizer, phrasings_list):
    import torch
    out = []
    with torch.inference_mode():
        for phrasings in phrasings_list:
            texts = [t.replace("CLASSNAME", p) for p in phrasings for t in prompts.TEMPLATES]
            tok = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to("cuda")
            emb = torch.nn.functional.normalize(model.get_text_features(**tok), dim=-1).mean(0)
            out.append((emb / emb.norm()).float().cpu().numpy())
    return np.stack(out)


def text_space():
    """proj (stored image embedding -> image-text space), class and term text embeddings."""
    cache = out_dir() / "text_space.npz"
    if cache.exists():
        d = np.load(cache)
        return d["proj"], d["classes"], d["terms"]
    import torch
    class_phrasings = list(prompts.CLASSES.values())
    term_phrasings = [[t] for t in prompts.TERMS]
    if SPACE == "plip":
        from transformers import AutoTokenizer, CLIPModel
        from .encoders import PLIP_HUB
        model = CLIPModel.from_pretrained(PLIP_HUB).cuda().eval()
        tokenizer = AutoTokenizer.from_pretrained(PLIP_HUB)
        proj = np.eye(model.config.projection_dim, dtype=np.float32)    # stored PLIP embeddings are projected
        classes, terms = _text_plip(model, tokenizer, class_phrasings), _text_plip(model, tokenizer, term_phrasings)
    else:
        from conch.open_clip_custom import create_model_from_pretrained
        model, _ = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/CONCH")
        model = model.cuda().eval()
        _check_projection(model)
        proj = model.visual.proj_contrast.detach().float().cpu().numpy()
        classes, terms = _text_conch(model, class_phrasings), _text_conch(model, term_phrasings)
    np.savez(cache, proj=proj, classes=classes, terms=terms)
    del model
    torch.cuda.empty_cache()
    return proj, classes, terms


def _check_projection(model, n=4):
    """Stored embedding @ proj_contrast equals CONCH's contrastive image embedding."""
    import torch
    images = torch.randn(n, 3, 448, 448, device="cuda")
    with torch.inference_mode():
        stored = model.encode_image(images, proj_contrast=False, normalize=False)
        direct = model.encode_image(images, proj_contrast=True, normalize=True)
        projected = torch.nn.functional.normalize(stored @ model.visual.proj_contrast, dim=-1)
    assert (projected - direct).abs().max().item() < 1e-4


def he_embeddings(pixels, proj):
    """Image-text embedding of every study tile (float16, cached)."""
    path = out_dir() / "he_embedding.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    tmp = path.with_suffix(".tmp.npy")                  # written whole, then renamed: no partial cache
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(pixels), proj.shape[1]))
    for name in pixels.slide_names:
        source = cohort.study_rows(cohort.load_pixel_map(name))
        raw = np.asarray(np.load(embedding_path(SPACE, name), mmap_mode="r")[source], np.float32)
        image = raw @ proj
        out[pixels.rows_of(name)] = (image / np.linalg.norm(image, axis=1, keepdims=True)).astype(np.float16)
    out.flush()
    del out
    os.replace(tmp, path)
    return np.load(path, mmap_mode="r")


# --------------------------------------------------------------------------- encoders

def train_encoder(Z, T, loss, epochs=40, batch=2048, seed=0):
    """MLP from standardised MSI PCs to the unit sphere of the image-text space."""
    torch, dev = torch_device()
    torch.manual_seed(seed)
    net = mlp(torch, Z.shape[1], T.shape[1]).to(dev)
    log_scale = torch.nn.Parameter(torch.tensor(np.log(1 / 0.07), device=dev))
    params = list(net.parameters()) + ([log_scale] if loss == "clip" else [])
    steps = epochs * (len(Z) // batch)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2 if loss == "clip" else 1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(Z), device=dev, generator=gen)
        for i in range(0, len(Z) - batch + 1, batch):   # full batches: InfoNCE needs negatives
            idx = order[i:i + batch]
            p = torch.nn.functional.normalize(net(Z[idx]), dim=-1)
            t = T[idx]
            if loss == "clip":
                logits = log_scale.exp().clamp(max=100) * p @ t.T
                target = torch.arange(len(idx), device=dev)
                value = (torch.nn.functional.cross_entropy(logits, target)
                         + torch.nn.functional.cross_entropy(logits.T, target)) / 2
            else:
                value = 1 - (p * t).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            sched.step()
    net.eval()

    def encode(X):
        with torch.no_grad():
            return torch.cat([torch.nn.functional.normalize(net(X[i:i + 100_000]), dim=-1)
                              for i in range(0, len(X), 100_000)])
    return encode


def fit_ridge(Z, T, groups):
    torch, _ = torch_device()
    f = ridge_fit(Z, T, choose_alpha(Z, T, groups))
    return lambda X: torch.nn.functional.normalize(f(X), dim=-1)


def train_classifier(Z, y, k=3, epochs=30, batch=1024, seed=0):
    """Supervised baseline: class-balanced MLP on the annotation, returns logits."""
    torch, dev = torch_device()
    torch.manual_seed(seed)
    net = mlp(torch, Z.shape[1], k).to(dev)
    counts = torch.bincount(y, minlength=k).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=counts.sum() / (k * counts))
    steps = epochs * ((len(Z) + batch - 1) // batch)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(Z), device=dev)
        for i in range(0, len(Z), batch):
            idx = order[i:i + batch]
            value = loss_fn(net(Z[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            sched.step()
    net.eval()

    def predict(X):
        with torch.no_grad():
            return torch.cat([net(X[i:i + 100_000]) for i in range(0, len(X), 100_000)])
    return predict


# --------------------------------------------------------------------------- one fold

def retrieval(P, T, slides):
    """Inside each slide: rank percentile of the true tile, and top-1 hit rate."""
    rows = []
    for s in np.unique(slides):
        m = np.flatnonzero(slides == s)
        sim = P[m] @ T[m].T
        rank = (sim > sim.diagonal()[:, None]).float().sum(1)       # 0 = best
        rows.append({"slide": s, "n": len(m), "rank_percentile": float(1 - (rank / (len(m) - 1)).mean()),
                     "top1": float((rank == 0).float().mean()), "chance_top1": 1 / len(m)})
    return rows


def full_inputs(pixels, slide_names, pca, mean, sd):
    """Standardised MSI PCs of every study pixel of these slides, smoothed in PC space."""
    torch, dev = torch_device()
    full = np.load(sample_dir("msi_full.npy"), mmap_mode="r")
    out = {}
    for name in slide_names:
        rows = pixels.rows_of(name)
        scores = torch.cat([pca(np.asarray(full[rows[i:i + 50_000]], np.float32))
                            for i in range(0, len(rows), 50_000)]).cpu().numpy()
        x, y = pixels.table.x.values[rows], pixels.table.y.values[rows]
        smoothed = torch.as_tensor(gaussian_smooth(x, y, scores), device=dev)
        out[name] = (rows, (smoothed - mean) / sd)
    return out


def run_fold(f, data, pixels, train, test, oof, oof_logits):
    torch, dev = torch_device()
    t0 = time.time()
    inner = inner_groups(data["patient"][train], PARAMS.seed)
    pca = Pca(data["msi"][train], PARAMS.msi_pcs)
    raw_tr = pca(data["msi"][train])
    mean, sd = raw_tr.mean(0), raw_tr.std(0).clamp_min(1e-6)
    Ztr, Zte = (raw_tr - mean) / sd, (pca(data["msi"][test]) - mean) / sd
    T = torch.as_tensor(data["target"], device=dev)
    Ttr, Tte = T[train], T[test]
    encoders = {"ridge": fit_ridge(Ztr, Ttr, inner),
                "cosine": train_encoder(Ztr, Ttr, "cosine"),
                "clip": train_encoder(Ztr, Ttr, "clip")}
    labels = torch.as_tensor(data["annotation"][train], device=dev)
    keep = labels >= 0
    classifier = train_classifier(Ztr[keep], labels[keep].long())
    print(f"    fold {f}: encoders trained ({time.time() - t0:.0f}s)", flush=True)

    out = {"fidelity": [], "retrieval": []}
    for name, encode in encoders.items():
        P = encode(Zte)
        out["fidelity"].append({"fold": f, "encoder": name, "cos": float((P * Tte).sum(1).mean()),
                                "cos_shuffled": float((P * Tte[torch.randperm(len(Tte), device=dev)]).sum(1).mean())})
        out["retrieval"] += [{"fold": f, "encoder": name, **r} for r in retrieval(P, Tte, data["slide"][test])]
    test_slides = np.unique(data["slide"][test])
    for name, (rows, Z) in full_inputs(pixels, test_slides, pca, mean, sd).items():
        for enc, encode in encoders.items():
            oof[enc][rows] = encode(Z).cpu().numpy().astype(np.float16)
        oof_logits[rows] = classifier(Z).cpu().numpy()
    print(f"    fold {f}: {len(test_slides)} test slides embedded ({time.time() - t0:.0f}s)", flush=True)
    return out


def _inputs():
    pixels = load_pixels()
    proj, classes, terms = text_space()
    he = he_embeddings(pixels, proj)
    data = load_sample()
    data["target"] = np.asarray(he[data["rows"]], np.float32)
    data["annotation"] = pixels.table.annotation3.values[data["rows"]].astype(np.int64)
    assert (pixels.table.slide.values[data["rows"]] == data["slide"]).all()
    assert np.isfinite(data["target"]).all()
    return pixels, proj, classes, terms, he, data


# --------------------------------------------------------------------------- evaluation helpers

def similarities(E, text, chunk=200_000):
    out = np.empty((len(E), len(text)), np.float32)
    for i in range(0, len(E), chunk):
        out[i:i + chunk] = np.asarray(E[i:i + chunk], np.float32) @ text.T
    return out


def within_slide(values, slide_index):
    n = slide_index.max() + 1
    sums = np.zeros((n, values.shape[1]))
    np.add.at(sums, slide_index, values)
    return values - (sums / np.bincount(slide_index, minlength=n)[:, None])[slide_index]


def pearson_columns(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0))


def three_way(score, annotation):
    m = annotation >= 0
    pred, truth = score[m].argmax(1), annotation[m]
    recall = [float((pred[truth == c] == c).mean()) for c in range(3)]
    return {"balanced_accuracy": balanced_accuracy_score(truth, pred), "accuracy": float((pred == truth).mean()),
            **{f"recall_{n}": r for n, r in zip(CLASS_NAMES, recall)}}


def within_aucs(score, annotation, slide_index, slide_names):
    """score columns: normal, CCA, HCC. AUCs inside slides holding both classes."""
    rows = []
    for s in np.unique(slide_index):
        m = slide_index == s
        a, sc = annotation[m], score[m]
        n = np.bincount(a[a >= 0], minlength=3)
        if n[1] >= PARAMS.min_class_px and n[2] >= PARAMS.min_class_px:
            t = np.isin(a, (1, 2))
            rows.append({"slide": slide_names[s], "task": "HCC vs CCA", "n": int(t.sum()),
                         "auc": roc_auc_score(a[t] == 2, sc[t, 2] - sc[t, 1])})
        if n[0] >= PARAMS.min_class_px and n[1] + n[2] >= PARAMS.min_class_px:
            t = a >= 0
            rows.append({"slide": slide_names[s], "task": "tumour vs normal", "n": int(t.sum()),
                         "auc": roc_auc_score(a[t] > 0, np.maximum(sc[t, 1], sc[t, 2]) - sc[t, 0])})
    return rows


def class_columns():
    names = list(prompts.CLASSES)
    return [names.index(c) for c in prompts.THREE]


def _oof(directory):
    oof = {e: np.load(directory / f"oof_{e}.npy", mmap_mode="r") for e in ENCODERS}
    for e in ENCODERS:
        assert not np.isnan(np.asarray(oof[e][::997], np.float32)).any(), f"{directory} {e}: pixels without a fold"
    return oof, np.load(directory / "oof_logits.npy")


def centred_scores(he, oof, classes):
    sims = {he_name(): similarities(he, classes)}
    for e in ENCODERS:
        sims[f"MSI {e}"] = similarities(oof[e], classes)
    return {k: v - v.mean(0) for k, v in sims.items()}


# --------------------------------------------------------------------------- patient CV

def run():
    torch, _ = torch_device()
    fold_dir = out_dir("folds")
    pixels, proj, classes, terms, he, data = _inputs()
    fold = patient_folds(data["patient"], PARAMS.n_folds, PARAMS.seed)
    paths = {e: out_dir() / f"oof_{e}.npy" for e in ENCODERS}
    if not (all(p.exists() for p in paths.values()) and (out_dir() / "oof_logits.npy").exists()):
        oof = {e: np.full((len(pixels), proj.shape[1]), np.nan, np.float16) for e in ENCODERS}
        oof_logits = np.full((len(pixels), 3), np.nan, np.float32)
        for f in range(PARAMS.n_folds):
            print(f"  part B ({SPACE}): fold {f}", flush=True)
            res = run_fold(f, data, pixels, np.flatnonzero(fold != f), np.flatnonzero(fold == f), oof, oof_logits)
            pickle.dump(res, open(fold_dir / f"f{f}.pkl", "wb"))
            torch.cuda.empty_cache()
        for e, p in paths.items():
            np.save(p.with_suffix(".tmp.npy"), oof[e])
            os.replace(p.with_suffix(".tmp.npy"), p)
        np.save(out_dir() / "oof_logits.tmp.npy", oof_logits)
        os.replace(out_dir() / "oof_logits.tmp.npy", out_dir() / "oof_logits.npy")
    folds = [pickle.load(open(fold_dir / f"f{f}.pkl", "rb")) for f in range(PARAMS.n_folds)]
    pd.DataFrame([r for o in folds for r in o["fidelity"]]).round(4).to_csv(out_dir() / "fidelity.csv", index=False)
    pd.DataFrame([r for o in folds for r in o["retrieval"]]).round(4).to_csv(out_dir() / "retrieval.csv", index=False)
    evaluate(pixels, he, classes, terms)


def evaluate(pixels, he, classes, terms):
    oof, logits = _oof(out_dir())
    annotation = pixels.table.annotation3.values.astype(np.int64)
    si, names = pixels.slide_index, pixels.slide_names
    cols = class_columns()
    centred = centred_scores(he, oof, classes)
    rows, auc_rows = [], []
    for source, c in centred.items():
        rows.append({"source": source, "kind": "zero-shot", **three_way(c[:, cols], annotation)})
        auc_rows += [{"source": source, **r} for r in within_aucs(c[:, cols], annotation, si, names)]
    rows.append({"source": SUPERVISED, "kind": "supervised", **three_way(logits, annotation)})
    auc_rows += [{"source": SUPERVISED, **r} for r in within_aucs(logits, annotation, si, names)]
    pd.DataFrame(rows).round(4).to_csv(out_dir() / "zero_shot_vs_annotation.csv", index=False)
    aucs = pd.DataFrame(auc_rows)
    aucs.round(4).to_csv(out_dir() / "within_slide_auc.csv", index=False)
    print(pd.DataFrame(rows)[["source", "balanced_accuracy"]].round(3).to_string(index=False), flush=True)
    print(aucs.groupby(["task", "source"]).auc.agg(["mean", "count"]).round(3).to_string(), flush=True)

    he_w = within_slide(centred[he_name()], si)
    agree = []
    for enc in ENCODERS:
        c = centred[f"MSI {enc}"]
        r_pool, r_within = pearson_columns(c, centred[he_name()]), pearson_columns(within_slide(c, si), he_w)
        agree += [{"encoder": enc, "class": n, "r_pooled": a, "r_within_slide": b}
                  for n, a, b in zip(prompts.CLASSES, r_pool, r_within)]
    pd.DataFrame(agree).round(4).to_csv(out_dir() / "class_agreement.csv", index=False)


# --------------------------------------------------------------------------- confidence intervals

def _boot_weights(n_patients, seed=0):
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_patients, size=(PARAMS.n_bootstrap, n_patients))
    return np.stack([np.bincount(d, minlength=n_patients) for d in draws])


def _ci(point, boots):
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate": point, "ci_low": lo, "ci_high": hi}


def _patients(pixels):
    patient = {s.name: s.patient for s in cohort.load_slides()}
    names = sorted(set(patient.values()))
    slide_patient = np.array([names.index(patient[s]) for s in pixels.slide_names])
    return names, patient, slide_patient


def confidence():
    """95% patient-bootstrap CIs; every statistic is recomputed from per-patient sufficient
    statistics, and paired differences use the same resamples."""
    pixels = load_pixels()
    proj, classes, terms = text_space()
    he = he_embeddings(pixels, proj)
    oof, logits = _oof(out_dir())
    annotation = pixels.table.annotation3.values.astype(np.int64)
    si = pixels.slide_index
    names, patient, slide_patient = _patients(pixels)
    pi = slide_patient[si]
    n_pat = len(names)
    W = _boot_weights(n_pat)
    HE = he_name()
    rows = []
    cols = class_columns()
    centred = centred_scores(he, oof, classes)
    preds = {k: v[:, cols].argmax(1) for k, v in centred.items()}
    preds[SUPERVISED] = logits.argmax(1)

    m = annotation >= 0
    bal = {}

    def ba(c):
        return np.mean(np.diagonal(c, axis1=-2, axis2=-1) / c.sum(-1), axis=-1)
    for k, p in preds.items():
        conf = np.zeros((n_pat, 3, 3))
        np.add.at(conf, (pi[m], annotation[m], p[m]), 1)
        bal[k] = (ba(conf.sum(0)), ba(np.einsum("bp,pij->bij", W, conf)))
        rows.append({"metric": "3-way balanced accuracy", "source": k, **_ci(*bal[k])})
    for a, b in (("MSI ridge", HE), ("MSI cosine", HE), ("MSI ridge", SUPERVISED), ("MSI cosine", "MSI clip")):
        rows.append({"metric": "3-way balanced accuracy, difference", "source": f"{a} - {b}",
                     **_ci(bal[a][0] - bal[b][0], bal[a][1] - bal[b][1])})

    aucs = pd.read_csv(out_dir() / "within_slide_auc.csv")
    for task, t in aucs.groupby("task"):
        piv = t.pivot(index="slide", columns="source", values="auc")
        pat = np.array([names.index(patient[s]) for s in piv.index])
        w = W[:, pat]
        means = {k: (piv[k].mean(), (w * piv[k].values).sum(1) / w.sum(1)) for k in piv.columns}
        for k, (pt, bt) in means.items():
            rows.append({"metric": f"within-slide AUC, {task}", "source": k, **_ci(pt, bt),
                         "n_slides": len(piv), "n_patients": len(set(pat))})
        for a, b in (("MSI ridge", HE), ("MSI cosine", HE), ("MSI ridge", SUPERVISED), ("MSI cosine", SUPERVISED)):
            rows.append({"metric": f"within-slide AUC, {task}, difference", "source": f"{a} - {b}",
                         **_ci(means[a][0] - means[b][0], means[a][1] - means[b][1]),
                         "n_slides": len(piv), "n_patients": len(set(pat))})

    he_w = within_slide(centred[HE], si)
    for e in ENCODERS:
        ms_w = within_slide(centred[f"MSI {e}"], si)
        sab, saa, sbb = (np.zeros((n_pat, len(classes))) for _ in range(3))
        np.add.at(sab, pi, ms_w * he_w)
        np.add.at(saa, pi, ms_w ** 2)
        np.add.at(sbb, pi, he_w ** 2)
        point = sab.sum(0) / np.sqrt(saa.sum(0) * sbb.sum(0))
        boot = (W @ sab) / np.sqrt((W @ saa) * (W @ sbb))
        for j, c in enumerate(prompts.CLASSES):
            rows.append({"metric": "MSI-H&E within-slide r", "source": f"MSI {e}", "class": c,
                         **_ci(point[j], boot[:, j])})

    for e in ENCODERS:
        cos = np.empty(len(pixels), np.float32)
        for i in range(0, len(pixels), 200_000):
            cos[i:i + 200_000] = (np.asarray(oof[e][i:i + 200_000], np.float32)
                                  * np.asarray(he[i:i + 200_000], np.float32)).sum(1)
        s, n = np.bincount(pi, cos, n_pat), np.bincount(pi, minlength=n_pat)
        rows.append({"metric": "cos(MSI, H&E), all pixels", "source": f"MSI {e}", **_ci(s.sum() / n.sum(), (W @ s) / (W @ n))})

    ret = pd.read_csv(out_dir() / "retrieval.csv")
    for e, t in ret.groupby("encoder"):
        w = W[:, np.array([names.index(patient[s]) for s in t.slide])]
        for col in ("rank_percentile", "top1"):
            rows.append({"metric": f"within-slide retrieval {col}", "source": f"MSI {e}",
                         **_ci(t[col].mean(), (w * t[col].values).sum(1) / w.sum(1))})

    # open vocabulary: within-slide r per term on a 300k-pixel subsample; median over terms
    sub = np.sort(np.random.default_rng(0).choice(len(pixels), 300_000, replace=False))
    he_t = within_slide(similarities(he[sub], terms), si[sub])
    liver = np.array([c == "liver" for c in prompts.CATEGORIES])
    for e in ENCODERS:
        ms_t = within_slide(similarities(oof[e][sub], terms), si[sub])
        sab, saa, sbb = (np.zeros((n_pat, len(prompts.TERMS))) for _ in range(3))
        np.add.at(sab, pi[sub], ms_t * he_t)
        np.add.at(saa, pi[sub], ms_t ** 2)
        np.add.at(sbb, pi[sub], he_t ** 2)
        point = sab.sum(0) / np.sqrt(saa.sum(0) * sbb.sum(0))
        boot = (W @ sab) / np.sqrt((W @ saa) * (W @ sbb))
        rows.append({"metric": "open vocabulary, median within-slide r", "source": f"MSI {e}",
                     **_ci(np.median(point), np.median(boot, 1))})
        rows.append({"metric": "open vocabulary, liver terms, median within-slide r", "source": f"MSI {e}",
                     **_ci(np.median(point[liver]), np.median(boot[:, liver], 1))})
        rows += [{"metric": "open vocabulary term within-slide r", "source": f"MSI {e}", "class": t,
                  **_ci(point[j], boot[:, j])} for j, t in enumerate(prompts.TERMS)]
    out = pd.DataFrame(rows)
    out.round(4).to_csv(out_dir() / "confidence_intervals.csv", index=False)
    return out


# --------------------------------------------------------------------------- centring check

def centring_check():
    """Class scores centred on the training patients of each fold instead of the whole
    cohort: change in the 3-class balanced accuracy and the within-slide AUCs."""
    pixels = load_pixels()
    proj, classes, _ = text_space()
    he = he_embeddings(pixels, proj)
    oof, _ = _oof(out_dir())
    annotation = pixels.table.annotation3.values.astype(np.int64)
    si, names = pixels.slide_index, pixels.slide_names
    patient = {s.name: s.patient for s in cohort.load_slides()}
    pixel_patient = np.array([patient[n] for n in names])[si]
    fold_of_slide = patient_folds(np.array([patient[n] for n in names]), PARAMS.n_folds, PARAMS.seed)
    pixel_fold = fold_of_slide[si]
    cols = class_columns()
    rows = []
    sims = {he_name(): similarities(he, classes), **{f"MSI {e}": similarities(oof[e], classes) for e in ENCODERS}}
    for source, s in sims.items():
        cohort_c = s - s.mean(0)
        fold_c = np.empty_like(s)
        for f in range(PARAMS.n_folds):
            test = pixel_fold == f
            fold_c[test] = s[test] - s[~test].mean(0)
        for label, c in (("cohort", cohort_c), ("training patients", fold_c)):
            aucs = pd.DataFrame(within_aucs(c[:, cols], annotation, si, names))
            rows.append({"source": source, "centring": label,
                         "balanced_accuracy": three_way(c[:, cols], annotation)["balanced_accuracy"],
                         **{f"auc {t}": g.auc.mean() for t, g in aucs.groupby("task")}})
    assert len(set(pixel_patient)) == len(set(patient.values()))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out_dir() / "centring_check.csv", index=False)
    print(table.round(4).to_string(index=False), flush=True)
    return table


# --------------------------------------------------------------------------- leave one campaign out

def run_loco():
    """Train on all campaigns but one, test on the held-out one. Patients with a slide in
    the test campaign are removed from training entirely. Same settings and seeds."""
    torch, _ = torch_device()
    loco = out_dir("loco")
    pixels, proj, classes, terms, he, data = _inputs()
    campaign = {s.name: s.campaign for s in cohort.load_slides()}
    data["campaign"] = np.array([campaign[s] for s in data["slide"]])
    if not all(data["campaign"]):
        raise ValueError("leave-one-campaign-out needs the campaign column of the manifest")
    oof = {e: np.full((len(pixels), proj.shape[1]), np.nan, np.float16) for e in ENCODERS}
    oof_logits = np.full((len(pixels), 3), np.nan, np.float32)
    sizes = []
    for c in sorted(set(data["campaign"])):
        test = np.flatnonzero(data["campaign"] == c)
        held = list(set(data["patient"][test]))
        train = np.flatnonzero((data["campaign"] != c) & ~np.isin(data["patient"], held))
        sizes.append({"campaign": c, "test_slides": len(set(data["slide"][test])),
                      "train_slides": len(set(data["slide"][train])),
                      "train_patients": len(set(data["patient"][train])),
                      "dropped_train_slides": len(set(data["slide"][(data["campaign"] != c)
                                                                    & np.isin(data["patient"], held)]))})
        print(f"  hold out {c}: {sizes[-1]}", flush=True)
        run_fold(c, data, pixels, train, test, oof, oof_logits)
        torch.cuda.empty_cache()
    for e in ENCODERS:
        np.save(loco / f"oof_{e}.npy", oof[e])
    np.save(loco / "oof_logits.npy", oof_logits)
    pd.DataFrame(sizes).to_csv(loco / "split_sizes.csv", index=False)
    loco_report()


def _scores(directory, he_centred, classes):
    cols = class_columns()
    oof, logits = _oof(directory)
    out = {he_name(): he_centred[:, cols]}
    for e in ENCODERS:
        s = similarities(oof[e], classes)
        out[f"MSI {e}"] = (s - s.mean(0))[:, cols]
    out[SUPERVISED] = logits
    return out


def loco_report():
    """Patient CV vs LOCO on the same pixels: 3-class balanced accuracy and within-slide AUCs,
    pooled and per held-out campaign, with patient-bootstrap CIs of LOCO - CV."""
    pixels = load_pixels()
    proj, classes, _ = text_space()
    he_sim = similarities(he_embeddings(pixels, proj), classes)
    he_sim -= he_sim.mean(0)
    designs = {"patient CV": _scores(out_dir(), he_sim, classes),
               "leave campaign out": _scores(out_dir("loco"), he_sim, classes)}
    a = pixels.table.annotation3.values.astype(np.int64)
    si, names = pixels.slide_index, pixels.slide_names
    slides = {s.name: s for s in cohort.load_slides()}
    slide_campaign = np.array([slides[n].campaign for n in names])
    patients = sorted({s.patient for s in slides.values()})
    slide_patient = np.array([patients.index(slides[n].patient) for n in names])
    rng = np.random.default_rng(0)

    per_slide = []
    m = a >= 0
    for design, scores in designs.items():
        for src, sc in scores.items():
            conf = np.zeros((len(names), 3, 3))
            np.add.at(conf, (si[m], a[m], sc[m].argmax(1)), 1)
            aucs = {r["slide"] + "|" + r["task"]: r["auc"] for r in within_aucs(sc, a, si, names)}
            for k, name in enumerate(names):
                per_slide.append({"design": design, "source": src, "slide": name, "slide_index": k,
                                  "campaign": slide_campaign[k], "patient": slide_patient[k], "conf": conf[k],
                                  "auc_hcc_cca": aucs.get(f"{name}|HCC vs CCA", np.nan),
                                  "auc_tumour": aucs.get(f"{name}|tumour vs normal", np.nan)})
    ps = pd.DataFrame(per_slide)

    def metrics(t, w):
        conf = np.einsum("bs,sij->bij", w, np.stack(t.conf.values))
        out = {"3-way balanced accuracy": np.nanmean(np.diagonal(conf, axis1=-2, axis2=-1) / conf.sum(-1), -1)}
        for col, name in (("auc_hcc_cca", "within-slide AUC HCC vs CCA"),
                          ("auc_tumour", "within-slide AUC tumour vs normal")):
            v = t[col].values
            ok = ~np.isnan(v)
            out[name] = (w[:, ok] * v[ok]).sum(1) / w[:, ok].sum(1) if ok.any() else np.full(len(w), np.nan)
        return out

    rows = []
    for scope in ["pooled"] + sorted(set(slide_campaign)):
        sel = ps if scope == "pooled" else ps[ps.campaign == scope]
        pats = sorted(sel.patient.unique())
        draws = rng.integers(0, len(pats), size=(PARAMS.n_bootstrap, len(pats)))
        Wp = np.stack([np.bincount(d, minlength=len(pats)) for d in draws])
        results = {}
        for (design, src), t in sel.groupby(["design", "source"], sort=False):
            t = t.sort_values("slide_index")
            pidx = np.array([pats.index(p) for p in t.patient])
            point, boot = metrics(t, np.ones((1, len(t)))), metrics(t, Wp[:, pidx])
            results[(design, src)] = (point, boot)
            for metric in point:
                rows.append({"scope": scope, "metric": metric, "design": design, "source": src,
                             "estimate": float(point[metric][0]), "ci_low": np.nanpercentile(boot[metric], 2.5),
                             "ci_high": np.nanpercentile(boot[metric], 97.5), "n_slides": int(t.slide.nunique())})
        for src in {s for _, s in results}:
            p_cv, b_cv = results[("patient CV", src)]
            p_lo, b_lo = results[("leave campaign out", src)]
            for metric in p_cv:
                d = b_lo[metric] - b_cv[metric]
                rows.append({"scope": scope, "metric": metric, "design": "LOCO - CV", "source": src,
                             "estimate": float(p_lo[metric][0] - p_cv[metric][0]),
                             "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(out_dir("loco") / "loco_vs_cv.csv", index=False)
    return out


# --------------------------------------------------------------------------- maps

def figure_maps(slides=None, encoder="cosine"):
    """Prompt maps of the H&E and of the out-of-fold MSI, and their pixel scatter.
    Default slides: the 4 mixed slides with most HCC and CCA, and one pure slide of each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pixels = load_pixels()
    proj, classes, _ = text_space()
    he = he_embeddings(pixels, proj)
    oof, _ = _oof(out_dir())
    centred = centred_scores(he, oof, classes)
    names = list(prompts.CLASSES)
    cols = [names.index(c) for c in MAP_CLASSES]
    a = pixels.table.annotation3.values
    if not slides:
        counts = pd.DataFrame({c: np.bincount(pixels.slide_index[a == i], minlength=len(pixels.slide_names))
                               for i, c in enumerate(CLASS_NAMES)}, index=pixels.slide_names)
        mixed = counts[(counts.CCA >= 2000) & (counts.HCC >= 2000)].min(1).sort_values(ascending=False).index[:4]
        slides = list(mixed)
        if (counts.CCA == 0).any() and (counts.HCC == 0).any():
            slides += [counts[counts.CCA == 0].HCC.idxmax(), counts[counts.HCC == 0].CCA.idxmax()]
    he_c, ms_c = centred[he_name()], centred[f"MSI {encoder}"]
    cmap = matplotlib.colors.ListedColormap(["#bbbbbb", "#4caf50", "#3a7bd5", "#c0504d"])
    for name in slides:
        rows = pixels.rows_of(name)
        x, y = pixels.table.x.values[rows], pixels.table.y.values[rows]
        x, y = x - x.min(), y - y.min()

        def grid(v):
            g = np.full((y.max() + 1, x.max() + 1), np.nan)
            g[y, x] = v
            return g
        fig, axes = plt.subplots(3, len(cols) + 1, figsize=(2.3 * (len(cols) + 1), 6.8), constrained_layout=True)
        for r in range(3):
            axes[r, 0].axis("off")
        axes[0, 0].imshow(grid(a[rows] + 1), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        axes[0, 0].set_title("annotation\ngrey none, green NTL\nblue CCA, red HCC", fontsize=7, loc="left")
        for j, c in enumerate(cols):
            u, v = he_c[rows, c], ms_c[rows, c]
            for r, (values, label) in enumerate(((u, "H&E"), (v, f"MSI ({encoder})"))):
                lo, hi = np.percentile(values, [2, 98])
                axes[r, j + 1].imshow(grid(values), cmap="magma", vmin=lo, vmax=hi, interpolation="nearest")
                axes[r, j + 1].set_title(f"{label}: {names[c]}", fontsize=8)
                axes[r, j + 1].axis("off")
            axes[2, j + 1].scatter(u, v, s=0.3, alpha=0.2, color="#3a7bd5", rasterized=True)
            axes[2, j + 1].set_title(f"r = {np.corrcoef(u, v)[0, 1]:.2f}", fontsize=8)
            axes[2, j + 1].set_xlabel("H&E", fontsize=7)
            axes[2, j + 1].set_ylabel("MSI", fontsize=7)
            axes[2, j + 1].tick_params(labelsize=6)
        fig.suptitle(f"{name}: {SPACES[SPACE]} prompt similarity, H&E tile vs MSI pixel (out-of-fold)",
                     x=0.01, ha="left", fontsize=10)
        fig.savefig(out_dir("maps") / f"{name}.png", dpi=110)
        plt.close(fig)
