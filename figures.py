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

### Style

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
    """
    Set the shared Matplotlib plotting defaults.

    Returns
    -------
    None
        Updates matplotlib.rcParams in place.
    """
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
    """
    Save a figure as a PNG file, creating the output directory if needed.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        File name without the .png extension.
    out_dir : pathlib.Path, optional
        Output directory. Default is FIGURES_DIR.

    Returns
    -------
    pathlib.Path
        Path to the saved PNG file.
    """
    out_dir = FIGURES_DIR if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def _label(emb_key):
    """
    Return the display name of an embedding, or its key if unknown.

    Parameters
    ----------
    emb_key : str
        Embedding key.

    Returns
    -------
    str
        Display name of the embedding.
    """
    return EMBEDDING_LABELS.get(emb_key, emb_key)


### Summary table

SUMMARY_METRICS = {
    "n_dims": "Dim.",
    "bal_acc_logreg": "Bal. acc.",
    "f1_logreg": "F1",
    "ARI_leiden": "ARI",
    "NMI_leiden": "NMI",
    "ARI_kmeans": "ARI",
    "NMI_kmeans": "NMI",
    "ASW": "ASW",
}


def summary_table(per_fold, clustering, emb_keys, marks=None):
    """
    Summarize logistic regression scores, clustering agreement and cell-type separation
    for each mark and embedding.

    Parameters
    ----------
    per_fold : pd.DataFrame
        Per-fold classification results with balanced_accuracy and macro_f1 columns.
    clustering : pd.DataFrame
        Clustering results with n_dims, ARI_leiden, NMI_leiden, ARI_kmeans, NMI_kmeans
        and ASW columns.
    emb_keys : list of str
        Embedding keys in the desired order.
    marks : list of str, optional
        Histone marks to include. Defaults to the marks in clustering.

    Returns
    -------
    pd.DataFrame
        One row per available mark and embedding, including mean and standard deviation
        of classification scores and clustering metrics.
    """

    marks = marks or list(dict.fromkeys(clustering["mark"]))
    rows = []

    for mark in marks:
        for emb in emb_keys:

            clust = clustering[
                (clustering["mark"] == mark)
                & (clustering["embedding"] == emb)
            ]

            if clust.empty:
                continue

            row = {
                "mark": mark,
                "embedding": emb,
                "method": _label(emb),
                "n_dims": int(clust["n_dims"].iloc[0])
            }

            # Classification: logistic regression
            scores = per_fold[
                (per_fold["mark"] == mark)
                & (per_fold["embedding"] == emb)
                & (per_fold["model"] == "logreg")
            ]

            row["bal_acc_logreg"] = scores["balanced_accuracy"].mean()
            row["bal_acc_logreg_std"] = scores["balanced_accuracy"].std()

            row["f1_logreg"] = scores["macro_f1"].mean()
            row["f1_logreg_std"] = scores["macro_f1"].std()

            # Clustering agreement: Leiden
            row["ARI_leiden"] = float(clust["ARI_leiden"].iloc[0])
            row["NMI_leiden"] = float(clust["NMI_leiden"].iloc[0])

            # Clustering agreement: K-means
            row["ARI_kmeans"] = float(clust["ARI_kmeans"].iloc[0])
            row["NMI_kmeans"] = float(clust["NMI_kmeans"].iloc[0])

            # Cell-type separation
            row["ASW"] = float(clust["ASW"].iloc[0])

            rows.append(row)

    return pd.DataFrame(rows)


def plot_summary_table(summary, separator_before=None, note=None):
    """
    Render the summary table with grouped metric headers and bold best scores.

    Parameters
    ----------
    summary : pd.DataFrame
        Summary returned by summary_table.
    separator_before : str, optional
        Embedding key before which to draw a horizontal separator.
    note : str, optional
        Note displayed below the table.

    Returns
    -------
    matplotlib.figure.Figure
        Summary table figure.
    """

    marks = list(dict.fromkeys(summary["mark"]))
    emb_keys = list(dict.fromkeys(summary["embedding"]))
    metrics = list(SUMMARY_METRICS)

    n_metrics = len(metrics)
    n_rows = len(emb_keys)

    # Column widths: embedding name + one block per modality
    widths = [2.1] + [
        0.65,  # Dimension
        1.05,  # Balanced accuracy
        0.85,  # F1
        0.85,  # ARI Leiden
        0.85,  # NMI Leiden
        0.85,  # ARI K-means
        0.85,  # NMI K-means
        1.00,  # ASW
    ] * len(marks)

    gap = 0.35

    x_left = np.cumsum([0] + widths[:-1]).astype(float)

    # Add space between modality blocks
    for i in range(len(marks)):
        x_left[1 + n_metrics * i:] += gap

    total = x_left[-1] + widths[-1]

    height = 4.5 + n_rows + (1.5 if note else 0)

    fig, ax = plt.subplots(
        figsize=(total * 0.70, height * 0.24)
    )

    ax.set_xlim(0, total)
    ax.set_ylim(height, 0)
    ax.axis("off")

    ### Helper functions

    def text(col, y, s, **kw):
        """
        Place text in a table cell.

        Parameters
        ----------
        col : int
            Column index.
        y : float
            Vertical coordinate.
        s : str
            Text to display.
        **kw : dict
            Additional keyword arguments passed to ax.text.

        Returns
        -------
        None
            Adds text to the enclosing axes.
        """
        center = col >= 1
        x = x_left[col] + (widths[col] / 2 if center else 0.05)

        ax.text(
            x, y, s,
            ha="center" if center else "left",
            va="center",
            **kw
        )

    def rule(y, x0=0, x1=total, lw=0.6):
        """
        Draw a horizontal table rule.

        Parameters
        ----------
        y : float
            Vertical coordinate.
        x0 : float, optional
            Left endpoint. Default is 0.
        x1 : float, optional
            Right endpoint. Defaults to the total table width.
        lw : float, optional
            Line width. Default is 0.6.

        Returns
        -------
        None
            Adds a line to the enclosing axes.
        """
        ax.plot(
            [x0, x1], [y, y],
            color=INK,
            lw=lw,
            solid_capstyle="butt"
        )

    def group_header(c0, c1, y, label, fontsize=7,
                     bold=False, underline=True):

        """
        Draw a centred header spanning a group of table columns.

        Parameters
        ----------
        c0 : int
            First column index.
        c1 : int
            Last column index, inclusive.
        y : float
            Vertical coordinate.
        label : str
            Header text.
        fontsize : float, optional
            Font size. Default is 7.
        bold : bool, optional
            Whether to use bold text. Default is False.
        underline : bool, optional
            Whether to draw a rule below the header. Default is True.

        Returns
        -------
        None
            Adds the header to the enclosing axes.
        """
        x0 = x_left[c0]
        x1 = x_left[c1] + widths[c1]

        ax.text(
            (x0 + x1) / 2,
            y,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=INK
        )

        if underline:
            rule(
                y + 0.35,
                x0 + 0.05,
                x1 - 0.05,
                lw=0.45
            )

    ### Headers

    rule(0.05, lw=0.9)

    for i, mark in enumerate(marks):

        c0 = 1 + n_metrics * i

        # Level 1: modality
        group_header(
            c0, c0 + 7,
            0.55, mark,
            fontsize=9,
            bold=True
        )

        # Level 2: evaluation categories
        group_header(
            c0 + 1, c0 + 2,
            1.35, "Classification"
        )

        group_header(
            c0 + 3, c0 + 6,
            1.35, "Clustering agreement"
        )

        group_header(
            c0 + 7, c0 + 7,
            1.35, "Separation",
            fontsize=6.2
        )

        # Level 3: algorithms
        group_header(
            c0 + 1, c0 + 2,
            2.15, "LogReg"
        )

        group_header(
            c0 + 3, c0 + 4,
            2.15, "Leiden"
        )

        group_header(
            c0 + 5, c0 + 6,
            2.15, "K-means"
        )

        # Level 4: individual metrics
        for j, metric in enumerate(metrics):
            text(
                c0 + j,
                3.0,
                SUMMARY_METRICS[metric],
                color=INK_2,
                fontsize=7
            )

    text(0, 3.0, "Embedding", color=INK_2)

    rule(3.55)

    ### Best values per modality and metric

    # Dimensions are excluded from the comparison.
    # Values are rounded to match the displayed precision.
    best = {
        (mark, metric): summary.loc[
            summary["mark"] == mark, metric
        ].round(3).max()

        for mark in marks
        for metric in metrics
        if metric != "n_dims"
    }

    ### Table body

    y = 4.0

    for emb in emb_keys:

        if emb == separator_before:
            rule(y - 0.5, lw=0.3)

        sub = summary[summary["embedding"] == emb]

        # Embedding name
        text(0, y, _label(emb))

        for i, mark in enumerate(marks):

            r = sub[sub["mark"] == mark]
            c0 = 1 + n_metrics * i

            for j, metric in enumerate(metrics):

                v = r[metric].iloc[0] if len(r) else np.nan

                bold = False

                if pd.isna(v):
                    s = "-"

                elif metric == "n_dims":
                    s = str(int(v))

                else:
                    s = f"{v:.3f}"

                    # Bold the best value, including displayed ties
                    bold = (
                        round(v, 3) == best[(mark, metric)]
                    )

                text(
                    c0 + j,
                    y,
                    s,
                    fontweight="bold" if bold else "normal"
                )

        y += 1

    # Bottom rule
    rule(y - 0.45, lw=0.9)

    # Optional note
    if note:
        ax.text(
            0.05,
            y + 0.35,
            note,
            ha="left",
            va="center",
            color=INK_2,
            fontsize=5.8
        )

    return fig

### Classification

def plot_classifier_comparison(per_fold, emb_keys, marks=None, models=None):
    """
    Compare mean balanced accuracy and standard deviation across outer CV folds for each
    classifier and embedding.

    Parameters
    ----------
    per_fold : pd.DataFrame
        Per-fold results with mark, embedding, model and balanced_accuracy columns.
    emb_keys : list of str
        Embedding keys to compare.
    marks : list of str, optional
        Histone marks to plot. Defaults to the marks in per_fold.
    models : list of str, optional
        Classifier keys. Defaults to available classifiers in CLASSIFIER_LABELS order.

    Returns
    -------
    matplotlib.figure.Figure
        Classifier comparison with one panel per mark.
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

        ax.set_ylim(np.floor(lo * 20) / 20, 1.0)
    axes[0].set_ylabel("Balanced accuracy (5-fold nested CV)")
    axes[-1].legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), labelcolor=INK_2)
    fig.tight_layout()
    return fig

### UMAP

def _umap_axes(ax):
    """
    Format a UMAP panel with visible borders and no ticks or grid.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to format.

    Returns
    -------
    None
        Modifies the axes in place.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(AXIS)

def plot_umap_grid(adatas, emb_keys, color_key=LABEL_KEY, label_groups=True, seed=SEED):
    """
    Compute and plot UMAP projections for each mark and embedding, using consistent
    group colours.

    Parameters
    ----------
    adatas : dict of str to anndata.AnnData
        AnnData objects indexed by histone mark.
    emb_keys : list of str
        Embedding keys used to compute UMAP.
    color_key : str, optional
        Column in adata.obs used for colouring. Default is LABEL_KEY.
    label_groups : bool, optional
        Whether to label groups at their median coordinates. Default is True.
    seed : int, optional
        Random seed for UMAP. Default is SEED.

    Returns
    -------
    matplotlib.figure.Figure
        UMAP grid with marks as rows and embeddings as columns.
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


            if c == 0:
                ax.set_ylabel(mark, color=INK, fontsize=8)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, color=colors[g], label=g) for g in groups]
    fig.tight_layout()
    # legend below the panels, so that the figure keeps the page width
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(groups), 9), title=color_key, labelcolor=INK_2, fontsize=6,

               title_fontsize=6, handletextpad=0.2, columnspacing=1.0)
    return fig


def plot_umap_types_and_clusters(adata, emb_key, cluster_key, label_key=LABEL_KEY, seed=SEED,
                                 title=None):
    """
    Compare annotated cell types and clusters on the same UMAP projection. Each cluster
    is labelled with its identifier and majority cell type.

    Parameters
    ----------
    adata : anndata.AnnData
        Data containing the embedding and observation labels.
    emb_key : str
        Embedding key used to compute UMAP.
    cluster_key : str
        Column in adata.obs containing cluster assignments.
    label_key : str, optional
        Column containing annotated cell types. Default is LABEL_KEY.
    seed : int, optional
        Random seed for UMAP. Default is SEED.
    title : str, optional
        Overall figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Two UMAP panels showing annotated types and clusters.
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




def supervised_table(per_fold, emb_keys, marks=None):
    """
    Compute mean balanced accuracy over outer CV folds for five classifiers.

    Parameters
    ----------
    per_fold : pd.DataFrame
        Per-fold results with embedding, mark, model and balanced_accuracy columns.
    emb_keys : list of str
        Embedding keys in the desired row order.
    marks : list of str, optional
        Histone marks. Defaults to H3K27ac and H3K27me3.

    Returns
    -------
    pd.DataFrame
        Mean scores with embeddings as rows and hierarchical (mark, classifier) columns.
    """

    marks = marks or ["H3K27ac", "H3K27me3"]
    models = ["logreg", "knn", "svm", "mlp", "rf"]

    # Mean balanced accuracy over the outer folds
    table = per_fold.pivot_table(
        index="embedding",
        columns=["mark", "model"],
        values="balanced_accuracy",
        aggfunc="mean"
    )

    # Keep the desired order of embeddings and classifiers
    columns = pd.MultiIndex.from_product(
        [marks, models],
        names=["mark", "model"]
    )

    table = table.reindex(
        index=emb_keys,
        columns=columns
    )

        # Rename the embeddings (rows)
    table = table.rename(index=EMBEDDING_LABELS)

    # Rename the classifiers (columns)
    table = table.rename(columns=CLASSIFIER_SHORT, level="model")
    table.index.name = "Embedding"

    return table

def plot_supervised_table(table):
    """
    Render supervised evaluation scores as a table, highlighting the best classifier for
    each embedding and mark.

    Parameters
    ----------
    table : pd.DataFrame
        Table returned by supervised_table.

    Returns
    -------
    matplotlib.figure.Figure
        Supervised evaluation table figure.
    """

    n_rows, n_cols = table.shape

    fig, ax = plt.subplots(
        figsize=(7.2, 2.2)
    )

    ax.axis("off")

    # Prepare the values displayed in the table
    cell_text = [
        [embedding] + [f"{v:.3f}" for v in row]
        for embedding, row in table.iterrows()
    ]

    # Classifier names
    col_labels = ["Embedding"] + [
        model for mark, model in table.columns
    ]

    first_col_width = 0.23
    score_col_width = (1 - first_col_width) / n_cols

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colWidths=[first_col_width]
                  + [score_col_width] * n_cols,
        bbox=[0, 0, 1, 0.85]
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)

    # Remove borders and align embedding names
    for (r, c), cell in tbl.get_celld().items():

        cell.set_edgecolor(INK)
        cell.set_linewidth(0.5)
        cell.set_facecolor("white")
        cell.visible_edges = ""

        if c == 0:
            cell.set_text_props(ha="left")

        # Horizontal line below classifier names
        if r == 0:
            cell.visible_edges = "B"

        # Horizontal line at the bottom
        if r == n_rows:
            cell.visible_edges = "B"

        # Separate full embeddings from truncated embeddings
        if r == 5:
            cell.visible_edges = "T"

    # Add the histone mark headers
    marks = table.columns.get_level_values(0).unique()

    for mark in marks:

        indices = np.where(
            table.columns.get_level_values(0) == mark
        )[0]

        x_start = first_col_width + indices[0] * score_col_width
        x_end = first_col_width + (indices[-1] + 1) * score_col_width

        ax.text(
            (x_start + x_end) / 2,
            0.92,
            mark,
            ha="center",
            va="center",
            fontsize=8,
            transform=ax.transAxes
        )

        ax.plot(
            [x_start + 0.005, x_end - 0.005],
            [0.85, 0.85],
            color=INK,
            lw=0.5,
            transform=ax.transAxes
        )

    # Top horizontal line
    ax.plot(
        [0, 1], [0.98, 0.98],
        color=INK,
        lw=0.8,
        transform=ax.transAxes
    )

        # Highlight the best classifier for each embedding and histone mark
    for r, (_, row) in enumerate(table.iterrows(), start=1):

        for mark in marks:

            # Find the columns corresponding to the histone mark
            indices = np.where(
                table.columns.get_level_values(0) == mark
            )[0]

            # Find the best balanced accuracy for this mark
            best_score = row.iloc[indices].max()

            # Highlight the best classifier(s) in bold
            for c in indices:
                if row.iloc[c] == best_score:
                    tbl[(r, c + 1)].get_text().set_weight("bold")
                    
    fig.tight_layout()

    return fig

### Embedding dimension

SWEEP_METRICS = {
    "balanced_accuracy": "Bal. accuracy (logreg)",
    "macro_f1": "Macro F1 (logreg)",
    "ARI_leiden": "ARI (Leiden)",
    "NMI_leiden": "NMI (Leiden)",
    "ASW": "ASW (cell types)",
    "cLISI": "cLISI (lower is better)"
}


def plot_dimension_sweep(
    sweep,
    metrics=(
        "balanced_accuracy",
        "macro_f1",
        "ARI_leiden",
        "NMI_leiden",
        "ASW",
        "cLISI"
    ),
    marks=None,
    chosen=None
):
    """
    Plot evaluation metrics against embedding dimensionality on a logarithmic x-axis,
    with error bars when standard deviations are available.

    Parameters
    ----------
    sweep : pd.DataFrame
        Results for one embedding method with mark, embedding, n_dims, metric columns
        and optional metric_std columns.
    metrics : tuple of str, optional
        Metrics to plot. Defaults to balanced accuracy, macro-F1, Leiden ARI and NMI,
        ASW and cLISI.
    marks : list of str, optional
        Histone marks to plot. Defaults to the marks in sweep.
    chosen : int, optional
        Selected dimensionality indicated by a vertical line.

    Returns
    -------
    matplotlib.figure.Figure
        Dimension sweep with one panel per metric.
    """

    marks = marks or list(
        dict.fromkeys(sweep["mark"])
    )

    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(2.0 * len(metrics), 2.2)
    )

    axes = np.atleast_1d(axes)

    # Keep the same color for each histone mark
    mark_colors = {
        "H3K27ac": CATEGORICAL[0],
        "H3K27me3": CATEGORICAL[1]
    }

    for ax, metric in zip(axes, metrics):

        for mark in marks:

            s = sweep[
                sweep["mark"] == mark
            ].sort_values("n_dims")

            # Standard deviation for supervised metrics
            std = (
                s[metric + "_std"]
                if metric + "_std" in s.columns
                else None
            )

            ax.errorbar(
                s["n_dims"],
                s[metric],
                yerr=std,
                marker="o",
                ms=3,
                color=mark_colors[mark],
                elinewidth=0.8,
                capsize=0,
                label=mark
            )

        # Vertical line at the selected latent dimension
        if chosen is not None:
            ax.axvline(
                chosen,
                color=AXIS,
                ls=":",
                lw=1
            )

        # Logarithmic dimension axis
        ax.set_xscale("log")

        labelled = (2, 5, 10, 20, 49)

        ticks = [
            t for t in sorted(sweep["n_dims"].unique())
            if t in labelled
        ]

        ax.set_xticks(
            ticks,
            [str(t) for t in ticks]
        )

        ax.minorticks_off()

        ax.set_xlabel(
            f"{_label(sweep['embedding'].iloc[0])} dimensions"
        )

        ax.set_ylabel(
            SWEEP_METRICS.get(metric, metric)
        )

    # Common legend for all six panels
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(marks),
        frameon=False
    )

    fig.tight_layout(rect=[0, 0, 1, 0.87])

    return fig


### Error analysis

def per_class_f1(predictions, model, emb_keys, marks=None):
    """
    Compute per-class F1 scores from out-of-fold predictions.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions with mark, embedding, model, y_true and y_pred columns.
    model : str
        Classifier key to evaluate.
    emb_keys : list of str
        Embedding keys to include.
    marks : list of str, optional
        Histone marks. Defaults to the marks in predictions.

    Returns
    -------
    pd.DataFrame
        One row per mark, embedding and observed cell type, with n_cells and F1.
    """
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
    """
    Compute Spearman correlations of per-class F1 with median count depth and class
    size.

    Parameters
    ----------
    adatas : dict of str to anndata.AnnData
        AnnData objects indexed by mark, with preprocessed raw counts in X.
    f1_table : pd.DataFrame
        Per-class scores returned by per_class_f1.
    label_key : str, optional
        Column in adata.obs containing cell types. Default is LABEL_KEY.

    Returns
    -------
    pd.DataFrame
        One row per mark and embedding, with rho_F1_depth and rho_F1_size.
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
    """
    Plot per-class F1 heatmaps, ordering cell types by decreasing class size. The colour
    scale is clipped at 0.5.

    Parameters
    ----------
    f1_table : pd.DataFrame
        Per-class scores returned by per_class_f1.
    emb_keys : list of str
        Embedding keys in the desired column order.

    Returns
    -------
    matplotlib.figure.Figure
        One F1 heatmap per histone mark.
    """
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
    """
    Plot a confusion matrix with true types as rows and predicted types as columns.

    Parameters
    ----------
    predictions : pd.DataFrame
        Out-of-fold predictions with mark, embedding, model, y_true and y_pred columns.
    mark : str
        Histone mark to select.
    embedding : str
        Embedding key to select.
    model : str
        Classifier key to select.
    normalize : bool, optional
        Whether to normalize each row by its sum. Default is True.

    Returns
    -------
    matplotlib.figure.Figure
        Confusion matrix displaying fractions or cell counts.
    """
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


### Data and preprocessing 
def plot_cell_type_counts(adata, label_key=LABEL_KEY):
    """
    Plot the number of cells per annotated cell type in decreasing order.

    Parameters
    ----------
    adata : anndata.AnnData
        Data containing cell-type annotations.
    label_key : str, optional
        Column in adata.obs containing cell types. Default is LABEL_KEY.

    Returns
    -------
    matplotlib.figure.Figure
        Horizontal bar chart of cell-type counts.
    """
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
    """
    Plot metric heatmaps across bin sizes and prevalence thresholds at a fixed LSI
    dimensionality.

    Parameters
    ----------
    grid : pd.DataFrame
        Grid results with mark, n_dims, bin_factor, min_cells and the selected metric.
    metric : str, optional
        Metric to display. Default is ARI_leiden.
    n_dims : int, optional
        Number of LSI dimensions. Defaults to the maximum in grid.
    chosen : tuple of int, optional
        Selected (bin_factor, min_cells) setting to outline. Default is (BIN_FACTOR,
        MIN_CELLS).

    Returns
    -------
    matplotlib.figure.Figure
        Preprocessing heatmaps with a shared colour scale.
    """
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
    """
    Compare LSI scores across dimensionalities at the selected preprocessing setting.

    Parameters
    ----------
    grid : pd.DataFrame
        Grid results with mark, bin_factor, min_cells, n_dims and metric columns.
    metrics : tuple of str, optional
        Metrics to plot. Default is (ARI_leiden, ASW).
    chosen : tuple of int, optional
        Selected (bin_factor, min_cells) setting. Default is (BIN_FACTOR, MIN_CELLS).

    Returns
    -------
    matplotlib.figure.Figure
        One panel per metric and one line per mark.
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


### VAE training

def plot_training_curves(models):
    """
    Plot training and validation ELBO curves for each VAE.

    Parameters
    ----------
    models : dict
        Trained models indexed by (mark, model_name) tuples.

    Returns
    -------
    matplotlib.figure.Figure
        Training history panels arranged in two columns.
    """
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
