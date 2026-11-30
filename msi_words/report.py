"""The paper's tables and in-text numbers, from the results of every stage.

results/paper/report.md   every table, plus the numbers quoted in the text
results/paper/*.csv       the same tables as CSV
Sections whose results are missing are skipped. "x +- h": h is the half-width of the
95% patient-bootstrap interval, as in the paper.
"""

import pandas as pd

from . import config
from .config import CLUSTERINGS, MODEL_LABELS, MODELS, PARAMS

HE = {"conch": "H&E (CONCH image)", "plip": "H&E (PLIP image)"}
SOURCES = {"MSI ridge": "MSI, ridge", "MSI cosine": "MSI, cosine", "MSI clip": "MSI, InfoNCE",
           "MSI supervised (annotation)": "MSI, supervised"}


def _pm(est, lo, hi):
    return f"{est:.2f} ± {(hi - lo) / 2:.2f}"


def _diff(est, lo, hi):
    return f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def _read(*parts):
    path = config.results(*parts)
    return pd.read_csv(path) if path.exists() else None


def agreement(lines):
    cka, ari = _read("part_a", "agreement", "cka.csv"), _read("part_a", "agreement", "cluster_ari_summary.csv")
    if cka is None or ari is None:
        return
    pairs = [f"{a}-{b}" for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
    big = ari[ari.k >= 6]
    row_cka = {f"{r.a}-{r.b}": _pm(r.cka, r.ci_low, r.ci_high) for r in cka.itertuples()}
    row_ari = {p: f"{big[(big.kind == 'between') & (big.pair == p)]['mean'].min():.2f}–"
                  f"{big[(big.kind == 'between') & (big.pair == p)]['mean'].max():.2f}" for p in pairs}
    refit = " / ".join(f"{big[(big.kind == 'refit') & (big.pair == m)]['mean'].min():.2f}–"
                       f"{big[(big.kind == 'refit') & (big.pair == m)]['mean'].max():.2f}" for m in MODELS)
    table = pd.DataFrame({"": ["Linear CKA, global", "Cluster ARI (k = 6–40)"],
                          **{" – ".join(MODEL_LABELS[m] for m in p.split("-")): [row_cka[p], row_ari[p]] for p in pairs}})
    lines += ["## Table 1: agreement between foundation models", "", table.to_markdown(index=False), "",
              f"Own refit ARI (CONCH / Virchow2 / UNI2-h, k = 6–40): {refit}", ""]
    table.to_csv(config.results("paper", "table_agreement.csv"), index=False)


def features(lines):
    s = _read("part_a", "features", "feature_summary.csv")
    if s is None:
        return
    p = s[s.version == "processed"]
    rows = []
    for m in MODELS:
        mlp = p[(p.target == m) & (p.input == "msi") & (p.method == "mlp")].iloc[0]
        refs = p[(p.target == m) & (p.input != "msi")].sort_values("r2_mean").iloc[-1]
        rows.append({"Target": MODEL_LABELS[m], "MSI": f"{mlp.r2_mean:.2f} ± {mlp.r2_std:.2f}",
                     "MSI, within slide": f"{mlp.r2_within_mean:.2f} ± {mlp.r2_within_std:.2f}",
                     "Another H&E model": f"{refs.r2_mean:.2f} ± {refs.r2_std:.2f}",
                     "MSI R2 95% CI": f"[{mlp.r2_ci_low:.2f}, {mlp.r2_ci_high:.2f}]",
                     "PC1 MSI / H&E": f"{mlp.r2_pc1_mean:.2f} / {refs.r2_pc1_mean:.2f}",
                     "PC2 MSI": f"{mlp.r2_pc2_mean:.2f}",
                     "PC3–10 MSI": f"{min(mlp[f'r2_pc{j}_mean'] for j in range(3, 11)):.2f}–"
                                   f"{max(mlp[f'r2_pc{j}_mean'] for j in range(3, 11)):.2f}",
                     "within / total": f"{mlp.r2_within_mean / mlp.r2_mean:.0%}", "CKA": f"{mlp.cka_mean:.2f}"})
    table = pd.DataFrame(rows)
    lines += ["## Table 2: MSI → foundation-model embeddings (processed, MLP; mean ± s.d. over 15 folds)", "",
              table.to_markdown(index=False), ""]
    table.to_csv(config.results("paper", "table_features.csv"), index=False)


def clusters(lines):
    h = _read("part_a", "clusters", "headline.csv")
    if h is None:
        return
    mean = h.groupby("k")[["balanced_accuracy_mean", "balanced_accuracy_mean_he", "ami_mean", "ami_mean_he"]].mean()
    table = pd.DataFrame({
        "k": mean.index, "chance bal. acc.": [f"{1 / k:.3g}" for k in mean.index],
        "bal. acc. MSI": mean.balanced_accuracy_mean.round(2), "bal. acc. H&E": mean.balanced_accuracy_mean_he.round(2),
        "AMI MSI": mean.ami_mean.round(2), "AMI H&E": mean.ami_mean_he.round(2),
        "AMI ratio": (mean.ami_mean / mean.ami_mean_he).round(2)})
    k10 = h[h.k == 10]
    per_target = h.groupby("target").ami_mean.agg(["min", "max"]).round(2)
    lines += ["## Table 3: MSI → clusters (mean over the five clusterings, 15 folds)", "",
              table.to_markdown(index=False), "",
              f"k = 10, range over clusterings: bal. acc. MSI {k10.balanced_accuracy_mean.min():.2f}–"
              f"{k10.balanced_accuracy_mean.max():.2f}, H&E {k10.balanced_accuracy_mean_he.min():.2f}–"
              f"{k10.balanced_accuracy_mean_he.max():.2f}. AMI over k, per target: "
              + ", ".join(f"{MODEL_LABELS[t]} {r['min']}–{r['max']}" for t, r in per_target.loc[list(CLUSTERINGS)].iterrows()),
              ""]
    table.to_csv(config.results("paper", "table_clusters.csv"), index=False)


def part_b(lines, space="conch"):
    ci = _read(f"part_b_{space}", "confidence_intervals.csv")
    if ci is None:
        return
    loco = _read(f"part_b_{space}", "loco", "loco_vs_cv.csv")
    he = HE[space]

    def get(metric, source, cls=None):
        t = ci[(ci.metric == metric) & (ci.source == source)]
        if cls is not None:
            t = t[t["class"] == cls]
        return t.iloc[0] if len(t) else None

    rows = []
    for source, label in [(he, he)] + list(SOURCES.items()):
        row = {"Source": label}
        for metric, col in (("3-way balanced accuracy", "3-class"), ("within-slide AUC, HCC vs CCA", "HCC vs CCA"),
                            ("within-slide AUC, tumour vs normal", "Tumour vs NTL")):
            r = get(metric, source)
            row[col] = _pm(r.estimate, r.ci_low, r.ci_high) if r is not None else ""
        if loco is not None and source != he:
            r = loco[(loco.scope == "pooled") & (loco.metric == "3-way balanced accuracy")
                     & (loco.design == "leave campaign out") & (loco.source == source)]
            row["3-class, LOCO"] = _pm(*r.iloc[0][["estimate", "ci_low", "ci_high"]]) if len(r) else ""
        rows.append(row)
    table = pd.DataFrame(rows)
    name = "Table 4: zero-shot text queries" if space == "conch" else "PLIP anchor: zero-shot text queries"
    lines += [f"## {name} ({space.upper()} space)", "", table.to_markdown(index=False), ""]
    table.to_csv(config.results("paper", f"table_part_b_{space}.csv"), index=False)

    text = []
    for metric, a, b in (("3-way balanced accuracy, difference", "MSI ridge", he),
                         ("3-way balanced accuracy, difference", "MSI ridge", "MSI supervised (annotation)"),
                         ("within-slide AUC, HCC vs CCA, difference", "MSI ridge", he),
                         ("within-slide AUC, HCC vs CCA, difference", "MSI ridge", "MSI supervised (annotation)"),
                         ("within-slide AUC, HCC vs CCA, difference", "MSI cosine", he)):
        r = get(metric, f"{a} - {b}")
        if r is not None:
            text.append(f"- {metric.replace(', difference', '')}: {a} − {b} = {_diff(r.estimate, r.ci_low, r.ci_high)}")
    if loco is not None:
        for source in ("MSI ridge", "MSI supervised (annotation)"):
            for metric in ("3-way balanced accuracy", "within-slide AUC HCC vs CCA", "within-slide AUC tumour vs normal"):
                r = loco[(loco.scope == "pooled") & (loco.metric == metric) & (loco.design == "LOCO - CV")
                         & (loco.source == source)]
                cv = loco[(loco.scope == "pooled") & (loco.metric == metric) & (loco.design == "patient CV")
                          & (loco.source == source)]
                lo = loco[(loco.scope == "pooled") & (loco.metric == metric) & (loco.design == "leave campaign out")
                          & (loco.source == source)]
                if len(r):
                    text.append(f"- LOCO, {source}, {metric}: {cv.estimate.iloc[0]:.2f} → {lo.estimate.iloc[0]:.2f} "
                                f"({_diff(*r.iloc[0][['estimate', 'ci_low', 'ci_high']])})")
    agree = ci[ci.metric == "MSI-H&E within-slide r"].pivot(index="class", columns="source", values="estimate")
    if len(agree):
        text.append("- MSI–H&E within-slide r per class (ridge / cosine / InfoNCE): " + "; ".join(
            f"{c} {agree.loc[c, 'MSI ridge']:.2f} / {agree.loc[c, 'MSI cosine']:.2f} / {agree.loc[c, 'MSI clip']:.2f}"
            for c in agree.sort_values("MSI ridge", ascending=False).index))
    for metric, label in (("open vocabulary, median within-slide r", "open vocabulary (173 terms), median r"),
                          ("open vocabulary, liver terms, median within-slide r", "liver terms (24), median r"),
                          ("cos(MSI, H&E), all pixels", "cos(MSI, H&E)"),
                          ("within-slide retrieval rank_percentile", "within-slide retrieval rank percentile")):
        vals = [get(metric, f"MSI {e}") for e in ("ridge", "cosine", "clip")]
        if all(v is not None for v in vals):
            text.append(f"- {label} (ridge / cosine / InfoNCE): " + " / ".join(f"{v.estimate:.2f}" for v in vals))
    centring = _read(f"part_b_{space}", "centring_check.csv")
    if centring is not None:
        piv = centring.set_index(["source", "centring"])
        cols = [c for c in centring.columns if c not in ("source", "centring")]
        delta = (piv.xs("training patients", level=1)[cols] - piv.xs("cohort", level=1)[cols]).abs().max()
        text.append("- centring on training patients instead of the cohort, largest change: "
                    + ", ".join(f"{c} {delta[c]:.3f}" for c in cols))
    lines += ["### In-text numbers", ""] + text + [""]


def run():
    config.results("paper").mkdir(parents=True, exist_ok=True)
    lines = ["# Reproduced numbers", "",
             f"Work directory: `{config.WORK}`. ± = half-width of the 95% patient-bootstrap interval "
             f"({PARAMS.n_bootstrap} resamples) unless stated.", ""]
    agreement(lines)
    features(lines)
    clusters(lines)
    part_b(lines, "conch")
    part_b(lines, "plip")
    path = config.results("paper", "report.md")
    path.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\n-> {path}")
