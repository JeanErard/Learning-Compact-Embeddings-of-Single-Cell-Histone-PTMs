"""Figures and tables of the report, saved as PNG in figures/.

Every function returns a matplotlib Figure; save_figure writes it to
FIGURES_DIR. Colours: one fixed colour per embedding (the same in every
figure), sequential blue ramp for heatmaps, light background for print.
Figures of the report are drawn at their printed size (one column: 3.5 in,
full page width: 7.2 in), so that their fonts keep their size (6-8 pt) in the PDF.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score

from config import BIN_FACTOR, FIGURES_DIR, LABEL_KEY, MIN_CELLS, N_LATENT, SEED

# ===== Style =====
INK = "#191919"          # primary text
INK_2 = "#666666"        # secondary text (axis ticks, legends, notes)
GRID = "#e7e7e7"         # gridlines
AXIS = "#c2c2c2"         # baselines / axes
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

EMBEDDING_LABELS = {
    "X_lsi": "LSI",
    "X_spectral": "Spectral",
    "X_peakvi": "PeakVI",
    "X_poissonvi": "PoissonVI",
    f"X_lsi_{N_LATENT}": f"LSI ({N_LATENT} dim.)",
    f"X_spectral_{N_LATENT}": f"Spectral ({N_LATENT} dim.)",
}
# Colour follows the method: a truncated embedding keeps its parent's colour
EMBEDDING_COLORS = {
    "X_lsi": CATEGORICAL[0],
    "X_spectral": CATEGORICAL[1],
    "X_peakvi": CATEGORICAL[2],
    "X_poissonvi": CATEGORICAL[3],
    f"X_lsi_{N_LATENT}": CATEGORICAL[0],
    f"X_spectral_{N_LATENT}": CATEGORICAL[1],
}
EMBEDDING_MARKERS = {"X_lsi": "o", "X_spectral": "s", "X_peakvi": "^", "X_poissonvi": "D"}
CLASSIFIER_LABELS = {"logreg": "Logistic reg.", "knn": "kNN", "svm": "SVM (RBF)",
                     "mlp": "MLP", "rf": "Random forest"}
CLASSIFIER_SHORT = {"logreg": "LogReg", "knn": "kNN", "svm": "SVM", "mlp": "MLP", "rf": "RF"}
METRIC_LABELS = {"ARI_leiden": "ARI (Leiden)", "NMI_leiden": "NMI (Leiden)",
                 "ARI_kmeans": "ARI (KMeans)", "NMI_kmeans": "NMI (KMeans)",
                 "ASW": "ASW (cell types)"}


def set_style():
    """Matplotlib defaults shared by every figure (call once per notebook)."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
        "lines.linewidth": 1.2,
    })


def save_figure(fig, name, out_dir=None):
    """Save fig as out_dir/name.png (default out_dir: FIGURES_DIR); return the path."""
    out_dir = FIGURES_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def _label(emb_key):
    return EMBEDDING_LABELS.get(emb_key, emb_key)


# ===== Summary table =====
SUMMARY_METRICS = {
    "bal_acc_logreg": "Bal. acc.\n(logreg)",
    "bal_acc_knn": "Bal. acc.\n(kNN)",
    "ARI_leiden": "ARI\n(Leiden)",
    "ASW": "ASW\n(cell types)",
}


def summary_table(per_fold, clustering, emb_keys, marks=None):
    """One row per (mark, embedding) with the key numbers of the report.

    per_fold : per-fold classification scores (classification.evaluate_embeddings)
    clustering : clustering scores (clustering_scores.score_embeddings)
    Balanced accuracies are mean and std over the outer folds.
    """
    marks = marks or list(dict.fromkeys(clustering["mark"]))
    rows = []
    for mark in marks:
        for emb in emb_keys:
            clust = clustering[(clustering["mark"] == mark) & (clustering["embedding"] == emb)]
            if clust.empty:
                continue
            row = {"mark": mark, "embedding": emb, "method": _label(emb),
                   "n_dims": int(clust["n_dims"].iloc[0])}
            for model in ("logreg", "knn"):
                scores = per_fold[(per_fold["mark"] == mark) & (per_fold["embedding"] == emb)
                                  & (per_fold["model"] == model)]["balanced_accuracy"]
                row[f"bal_acc_{model}"] = scores.mean() if len(scores) else np.nan
                row[f"bal_acc_{model}_std"] = scores.std() if len(scores) else np.nan
            row["ARI_leiden"] = float(clust["ARI_leiden"].iloc[0])
            row["ASW"] = float(clust["ASW"].iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


def plot_summary_table(summary, separator_before=None, note=None):
    """Render summary_table() as a compact table figure (booktabs style).

    One block of columns per mark; the best value of each column is in bold.
    separator_before : embedding key before which a thin rule is drawn
        (e.g. the first equal-dimension row).
    """
    marks = list(dict.fromkeys(summary["mark"]))
    emb_keys = list(dict.fromkeys(summary["embedding"]))
    metrics = list(SUMMARY_METRICS)

    widths = [2.1, 0.6] + [1.75, 1.75, 1.05, 1.2] * len(marks)
    gap = 0.35                                   # space between the mark blocks
    x_left = np.cumsum([0] + widths[:-1]).astype(float)
    for i in range(len(marks)):                  # shift each mark block by the gap
        x_left[2 + 4 * i:] += gap
    total = x_left[-1] + widths[-1]
    n_rows = len(emb_keys)
    height = 3.0 + n_rows + (1 if note else 0)

    fig, ax = plt.subplots(figsize=(total * 0.61, height * 0.21))
    ax.set_xlim(0, total)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def text(col, y, s, **kw):
        center = col >= 1
        x = x_left[col] + (widths[col] / 2 if center else 0.05)
        ax.text(x, y, s, ha="center" if center else "left", va="center", **kw)

    def rule(y, x0=0, x1=total, lw=0.6):
        ax.plot([x0, x1], [y, y], color=INK, lw=lw, solid_capstyle="butt")

    # headers
    rule(0.05, lw=0.9)
    for i, mark in enumerate(marks):
        c0 = 2 + 4 * i
        x0, x1 = x_left[c0], x_left[c0 + 3] + widths[c0 + 3]
        ax.text((x0 + x1) / 2, 0.55, mark, ha="center", va="center", fontweight="bold")
        rule(0.95, x0 + 0.05, x1 - 0.05, lw=0.45)
    text(0, 1.75, "Embedding", color=INK_2)
    text(1, 1.75, "Dim.", color=INK_2)
    for i in range(len(marks)):
        for j, metric in enumerate(metrics):
            text(2 + 4 * i + j, 1.75, SUMMARY_METRICS[metric], color=INK_2, fontsize=6.2)
    rule(2.55)

    # body
    best = {(mark, m): summary.loc[summary["mark"] == mark, m].max()
            for mark in marks for m in metrics}
    y = 3.0
    for emb in emb_keys:
        if emb == separator_before:
            rule(y - 0.5, lw=0.3)
        sub = summary[summary["embedding"] == emb]
        text(0, y, _label(emb))
        text(1, y, str(int(sub["n_dims"].iloc[0])))
        for i, mark in enumerate(marks):
            r = sub[sub["mark"] == mark]
            for j, metric in enumerate(metrics):
                v = r[metric].iloc[0] if len(r) else np.nan
                if np.isnan(v):
                    s = "-"
                elif metric.startswith("bal_acc"):
                    s = f"{v:.3f} ± {r[metric + '_std'].iloc[0]:.3f}"
                else:
                    s = f"{v:.3f}"
                bold = not np.isnan(v) and np.isclose(v, best[(mark, metric)])
                text(2 + 4 * i + j, y, s, fontweight="bold" if bold else "normal")
        y += 1
    rule(y - 0.45, lw=0.9)
    if note:
        ax.text(0.05, y + 0.25, note, ha="left", va="center", color=INK_2, fontsize=5.8)
    return fig


# ===== Classification =====
def plot_classifier_comparison(per_fold, emb_keys, marks=None, models=None):
    """Balanced accuracy of every classifier on every embedding (mean ± std over folds).

    One panel per mark; within each classifier, one dot per embedding (fixed order
    and colour, marker shape as a second cue).
    """
    marks = marks or list(dict.fromkeys(per_fold["mark"]))
    models = models or [m for m in CLASSIFIER_LABELS if m in set(per_fold["model"])]
    stats = (per_fold.groupby(["mark", "embedding", "model"])["balanced_accuracy"]
             .agg(["mean", "std"]))
    lo = (stats["mean"] - stats["std"]).min()
    offsets = np.linspace(-0.27, 0.27, len(emb_keys))

    fig, axes = plt.subplots(1, len(marks), figsize=(0.6 * len(models) * len(marks) + 1.2, 2.3),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mark in zip(axes, marks):
        for off, emb in zip(offsets, emb_keys):
            means, stds = [], []
            for model in models:
                m, s = stats.loc[(mark, emb, model)] if (mark, emb, model) in stats.index else (np.nan, np.nan)
                means.append(m)
                stds.append(s)
            ax.errorbar(np.arange(len(models)) + off, means, yerr=stds, fmt=EMBEDDING_MARKERS.get(emb, "o"),
                        color=EMBEDDING_COLORS.get(emb), ms=4, mec="white", mew=0.5,
                        elinewidth=0.9, capsize=0, label=_label(emb))
        ax.set_xticks(np.arange(len(models)), [CLASSIFIER_SHORT[m] for m in models])
        ax.grid(axis="x", visible=False)
        ax.set_title(mark)
        ax.set_xlabel("Classifier")
        ax.set_ylim(np.floor(lo * 20) / 20, 1.0)
    axes[0].set_ylabel("Balanced accuracy (5-fold nested CV)")
    axes[-1].legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), labelcolor=INK_2)
    fig.tight_layout()
    return fig


# ===== UMAP =====
def _umap_axes(ax):
    """Boxed UMAP panel without ticks (UMAP coordinates have no unit)."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(AXIS)


def plot_umap_grid(adatas, emb_keys, color_key=LABEL_KEY, label_groups=True, seed=SEED):
    """UMAP of every embedding (columns) for every mark (rows), coloured by color_key.

    With label_groups=True each group is also named at its median position, so
    identity does not rely on colour alone (18 types exceed any safe palette).
    """
    from clustering import compute_umap

    marks = list(adatas)
    groups = sorted(set().union(*[set(a.obs[color_key].astype(str)) for a in adatas.values()]))
    cmap = plt.get_cmap("tab20")
    colors = {g: cmap(i % 20) for i, g in enumerate(groups)}

    fig, axes = plt.subplots(len(marks), len(emb_keys),
                             figsize=(1.75 * len(emb_keys), 1.75 * len(marks)), squeeze=False)
    for r, mark in enumerate(marks):
        adata = adatas[mark]
        labels = adata.obs[color_key].astype(str).to_numpy()
        for c, emb in enumerate(emb_keys):
            ax = axes[r, c]
            xy = compute_umap(adata, rep=emb, seed=seed)
            ax.scatter(xy[:, 0], xy[:, 1], s=0.8, c=[colors[g] for g in labels],
                       linewidths=0, rasterized=True)
            if label_groups:
                for g in np.unique(labels):
                    mx, my = np.median(xy[labels == g], axis=0)
                    ax.text(mx, my, g, fontsize=4.5, ha="center", va="center", color=INK,
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
            _umap_axes(ax)
            if r == 0:
                ax.set_title(_label(emb))
            if r == len(marks) - 1:
                ax.set_xlabel("UMAP 1")
            if c == 0:
                ax.set_ylabel(f"$\\bf{{{mark}}}$\nUMAP 2")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, color=colors[g], label=g) for g in groups]
    fig.tight_layout()
    # legend below the panels, so that the figure keeps the page width
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(groups), 9),
               title="Annotated cell type" if color_key == LABEL_KEY else color_key.capitalize(), labelcolor=INK_2, fontsize=6,
               title_fontsize=6, handletextpad=0.2, columnspacing=1.0)
    return fig


def plot_umap_types_and_clusters(adata, emb_key, cluster_key, label_key=LABEL_KEY, seed=SEED,
                                 title=None):
    """UMAP of one embedding, coloured by annotated type (left) and by cluster (right).

    Each group is named at its median position. The cluster panel shows, for each
    cluster, the annotated type that holds most of its cells, to read the
    agreement between the two partitions.
    """
    from clustering import compute_umap

    xy = compute_umap(adata, rep=emb_key, seed=seed)
    types = adata.obs[label_key].astype(str).to_numpy()
    clusters = adata.obs[cluster_key].astype(str).to_numpy()
    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.8))
    for ax, labels, name in zip(axes, (types, clusters), ("Annotated cell types", "Leiden clusters")):
        groups = sorted(np.unique(labels), key=lambda g: (len(g), g) if g.isdigit() else (0, g))
        colors = {g: cmap(i % 20) for i, g in enumerate(groups)}
        ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c=[colors[g] for g in labels], linewidths=0,
                   rasterized=True)
        for g in groups:
            mx, my = np.median(xy[labels == g], axis=0)
            if labels is clusters:   # cluster number and its majority type
                major = pd.Series(types[labels == g]).value_counts().index[0]
                text = f"{g}:{major}"
            else:
                text = g
            ax.text(mx, my, text, fontsize=3.8, ha="center", va="center", color=INK,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        _umap_axes(ax)
        ax.set_title(name)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    if title:
        fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    return fig


# ===== Embedding dimension =====
SWEEP_METRICS = {"macro_f1": "Macro F1 (logreg)", "balanced_accuracy": "Balanced accuracy (logreg)",
                 "ARI_leiden": "ARI (Leiden)", "NMI_leiden": "NMI (Leiden)", "ASW": "ASW (cell types)",
                 "cLISI": "cLISI (lower is better)"}


def plot_dimension_sweep(sweep, metrics=("macro_f1", "ARI_leiden"), marks=None, chosen=None):
    """Scores of an embedding vs its number of dimensions (dimension_sweep.dimension_sweep).

    One panel per metric, one line per mark (marks: subset to draw, default all);
    classification scores show the mean and std over the outer folds. `chosen`
    (optional) marks a size with a dotted line.
    """
    marks = marks or list(dict.fromkeys(sweep["mark"]))
    width = 3.5 if len(metrics) <= 2 else 7.2
    fig, axes = plt.subplots(1, len(metrics), figsize=(width, 1.6 if len(metrics) <= 2 else 1.45))
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        for mark, color in zip(marks, CATEGORICAL):
            s = sweep[sweep["mark"] == mark].sort_values("n_dims")
            std = s[metric + "_std"] if metric + "_std" in s else None
            ax.errorbar(s["n_dims"], s[metric], yerr=std, marker="o", ms=3, color=color,
                        elinewidth=0.8, capsize=0, label=mark)
        if chosen:
            ax.axvline(chosen, color=AXIS, ls=":", lw=1)
        ax.set_xscale("log")
        # every size is a marker; only well-spaced sizes are labelled (log axis)
        labelled = (2, 5, 10, 20, 30, 49) if len(metrics) <= 2 else (2, 5, 10, 20, 49)
        ticks = [t for t in sorted(sweep["n_dims"].unique()) if t in labelled]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel(f"{_label(sweep['embedding'].iloc[0])} dimensions")
        ax.set_ylabel(SWEEP_METRICS.get(metric, metric))
    np.atleast_1d(axes)[0].legend(labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    return fig


# ===== Error analysis =====
def per_class_f1(predictions, model, emb_keys, marks=None):
    """F1 score of every class, per (mark, embedding), from out-of-fold predictions."""
    marks = marks or list(dict.fromkeys(predictions["mark"]))
    rows = []
    for mark in marks:
        for emb in emb_keys:
            p = predictions[(predictions["mark"] == mark) & (predictions["embedding"] == emb)
                            & (predictions["model"] == model)]
            if p.empty:
                continue
            classes = np.sort(p["y_true"].unique())
            f1 = f1_score(p["y_true"], p["y_pred"], labels=classes, average=None, zero_division=0)
            counts = p["y_true"].value_counts()
            rows += [{"mark": mark, "embedding": emb, "cell_type": c, "n_cells": int(counts[c]),
                      "F1": v} for c, v in zip(classes, f1)]
    return pd.DataFrame(rows)


def per_class_depth_correlation(adatas, f1_table, label_key=LABEL_KEY):
    """Does the per-class F1 of each embedding follow the reads per cell of the class?

    For each mark, the median number of reads per cell of every class (raw
    counts after preprocessing) is compared with the per-class F1 (Spearman
    correlation over the classes). Also returns the correlation with class size.
    """
    from scipy.stats import spearmanr

    rows = []
    for mark, adata in adatas.items():
        depth = pd.Series(np.asarray(adata.X.sum(axis=1)).ravel(),
                          index=adata.obs[label_key].astype(str).to_numpy())
        median_depth = depth.groupby(level=0).median()
        sub = f1_table[f1_table["mark"] == mark]
        for emb, e in sub.groupby("embedding", sort=False):
            e = e.set_index("cell_type")
            rows.append({"mark": mark, "embedding": emb,
                         "rho_F1_depth": spearmanr(e["F1"], median_depth.loc[e.index])[0],
                         "rho_F1_size": spearmanr(e["F1"], e["n_cells"])[0]})
    return pd.DataFrame(rows)


def plot_per_class_f1(f1_table, emb_keys):
    """Heatmap of per-class F1 (rows: cell types, smallest classes at the bottom;
    columns: embeddings), one panel per mark."""
    marks = list(dict.fromkeys(f1_table["mark"]))
    fig, axes = plt.subplots(1, len(marks), figsize=(1.0 + 0.3 * len(emb_keys) * len(marks), 4.4),
                             squeeze=False, sharey=True)
    for k, (ax, mark) in enumerate(zip(axes[0], marks)):
        sub = f1_table[f1_table["mark"] == mark]
        order = (sub.drop_duplicates("cell_type").sort_values("n_cells", ascending=False))
        mat = sub.pivot(index="cell_type", columns="embedding", values="F1").loc[
            order["cell_type"], [e for e in emb_keys if e in set(sub["embedding"])]]
        im = ax.imshow(mat.to_numpy(), cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
        for (i, j), v in np.ndenumerate(mat.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if v > 0.85 else INK)
        ax.set_xticks(range(mat.shape[1]), [_label(e) for e in mat.columns], rotation=45, ha="right",
                      fontsize=6)
        if k == 0:   # same cells, hence same classes and sizes, for every mark
            ax.set_yticks(range(mat.shape[0]),
                          [f"{c} (n={n})" for c, n in zip(order["cell_type"], order["n_cells"])], fontsize=6)
        else:
            ax.tick_params(axis="y", left=False)
        ax.grid(False)
        ax.set_title(mark)
        ax.set_xlabel("Embedding")
        if k == 0:
            ax.set_ylabel("Cell type (number of cells)")
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6,
                 label="F1 score (colour scale clipped at 0.5;\nthe printed values are exact)")
    return fig


def plot_confusion(predictions, mark, embedding, model, normalize=True):
    """Confusion matrix (rows: true type, columns: predicted type), row-normalised."""
    p = predictions[(predictions["mark"] == mark) & (predictions["embedding"] == embedding)
                    & (predictions["model"] == model)]
    classes = p["y_true"].value_counts().index.tolist()   # largest classes first
    cm = confusion_matrix(p["y_true"], p["y_pred"], labels=classes).astype(float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap=BLUES, vmin=0, vmax=1 if normalize else None)
    for (i, j), v in np.ndenumerate(cm):
        if v >= 0.02:
            ax.text(j, i, f"{v:.2f}" if normalize else int(v), ha="center", va="center",
                    fontsize=4.3, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=5.5)
    ax.set_yticks(range(len(classes)), classes, fontsize=5.5)
    ax.set_xlabel("Predicted type")
    ax.set_ylabel("True type")
    ax.grid(False)
    ax.set_title(f"{mark} - {_label(embedding)} - {CLASSIFIER_LABELS.get(model, model)}")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Fraction of the true type" if normalize else "Cells")
    return fig


# ===== Data and preprocessing =====
def plot_cell_type_counts(adata, label_key=LABEL_KEY):
    """Number of cells per (grouped) cell type, largest first."""
    counts = adata.obs[label_key].astype(str).value_counts()
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    ax.barh(range(len(counts)), counts.to_numpy(), color=CATEGORICAL[0], height=0.7)
    ax.set_yticks(range(len(counts)), counts.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of cells")
    ax.set_title(f"{adata.n_obs} cells, {len(counts)} cell types")
    return fig


def plot_preprocessing_grid(grid, metric="ARI_leiden", n_dims=None,
                            chosen=(BIN_FACTOR, MIN_CELLS)):
    """Heatmap of `metric` over bin size (columns) x prevalence threshold (rows),
    one panel per mark, at a fixed number of LSI dimensions; the chosen setting
    is outlined."""
    n_dims = n_dims or int(grid["n_dims"].max())
    sub = grid[grid["n_dims"] == n_dims]
    marks = list(dict.fromkeys(sub["mark"]))
    vmin, vmax = sub[metric].min(), sub[metric].max()
    fig, axes = plt.subplots(1, len(marks), figsize=(1.55 * len(marks) + 0.4, 1.8), squeeze=False,
                             sharey=True)
    for k, (ax, mark) in enumerate(zip(axes[0], marks)):
        mat = sub[sub["mark"] == mark].pivot(index="min_cells", columns="bin_factor", values=metric)
        im = ax.imshow(mat.to_numpy(), cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto")
        for (i, j), v in np.ndenumerate(mat.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.8,
                    color="white" if v > vmin + 0.6 * (vmax - vmin) else INK)
        ax.set_xticks(range(mat.shape[1]), [f"{0.5 * b:g}" for b in mat.columns], fontsize=6)
        ax.set_yticks(range(mat.shape[0]), mat.index)
        ax.set_xlabel("Bin size (kb)")
        if k == 0:
            ax.set_ylabel("Min. cells per bin")
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.grid(False)
        ax.set_title(mark)
        if chosen[0] in mat.columns and chosen[1] in mat.index:
            j, i = list(mat.columns).index(chosen[0]), list(mat.index).index(chosen[1])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9,
                 label=f"{METRIC_LABELS.get(metric, metric)}, LSI {n_dims} dim.")
    return fig


def plot_grid_dims(grid, metrics=("ARI_leiden", "ASW"), chosen=(BIN_FACTOR, MIN_CELLS)):
    """Scores of the LSI vs its number of dimensions, at the chosen preprocessing.

    One panel per metric (no shared axis between different measures), one line per mark.
    """
    sub = grid[(grid["bin_factor"] == chosen[0]) & (grid["min_cells"] == chosen[1])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.65 * len(metrics), 2.2))
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        for mark, color in zip(dict.fromkeys(sub["mark"]), CATEGORICAL):
            s = sub[sub["mark"] == mark].sort_values("n_dims")
            ax.plot(s["n_dims"], s[metric], marker="o", ms=4, color=color, label=mark)
        ax.set_xlabel("LSI dimensions")
        ax.set_title(METRIC_LABELS.get(metric, metric))
    np.atleast_1d(axes)[-1].legend(labelcolor=INK_2)
    fig.tight_layout()
    return fig


# ===== VAE training =====
def plot_training_curves(models):
    """Train / validation ELBO of every VAE ({(mark, model_name): model}), one panel each."""
    from autoencoder import plot_history

    n = len(models)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 1.5 * nrows), squeeze=False)
    for k, (ax, ((mark, name), model)) in enumerate(zip(axes.ravel(), models.items())):
        plot_history(model, title=f"{_label('X_' + name)} - {mark}", ax=ax)
        ax.legend(fontsize=5, handlelength=1.5)
        if k % ncols:                      # axis labels on the outer panels only
            ax.set_ylabel("")
        if k < n - ncols:
            ax.set_xlabel("")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig
