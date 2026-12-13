"""LaTeX tables of the report, written from the CSV files of results/.

Every number of the report tables comes from these functions, so the tables
never have to be copied by hand. Each function returns the LaTeX code of one
booktabs tabular (no float environment: the caption stays in report.tex) and
write_all_tables() saves them in report/tables/, where report.tex reads them
with \\input. The best value of each column is in bold (ties included, at the
printed precision).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import N_LATENT, RESULTS_DIR, ROOT

TABLES_DIR = ROOT / "report" / "tables"
MARKS = ("H3K27ac", "H3K27me3")
CLASSIFIERS = {"logreg": "LogReg", "knn": "$k$NN", "svm": "SVM", "mlp": "MLP", "rf": "RF"}

# Embeddings in the order of the tables, with their number in the report (M1-M4)
TABLE_EMBEDDINGS = {
    "X_lsi": "M1 LSI",
    "X_spectral": "M2 Spectral",
    "X_peakvi": "M3 PeakVI",
    "X_poissonvi": "M4 PoissonVI",
    f"X_lsi_{N_LATENT}": f"M1 LSI ({N_LATENT} dim.)",
    f"X_spectral_{N_LATENT}": f"M2 Spectral ({N_LATENT} dim.)",
}
TRUNCATED = [k for k in TABLE_EMBEDDINGS if k.endswith(f"_{N_LATENT}")]


def _fmt(v, best, digits=3, std=None):
    """Value with `digits` decimals (minus sign in math mode), bold if equal to best."""
    if pd.isna(v):
        return "--"
    s = f"{v:.{digits}f}".replace("-", "$-$")
    if std is not None and not pd.isna(std):
        s += f"\\,{{\\scriptsize$\\pm${std:.{digits}f}}}"
    return f"\\textbf{{{s}}}" if round(v, digits) == round(best, digits) else s


def _table(values, columns, dims=None, stds=None, digits=3, rule_before=TRUNCATED):
    """Generic body: values[(mark, column)] is a Series indexed by embedding.

    columns : {column key: header}, repeated for each mark.
    """
    n = len(columns)
    first = "l" + ("c" if dims is not None else "")
    lines = [f"\\begin{{tabular}}{{{first}{('c' * n + ' ') * len(MARKS)}}}", "\\toprule"]
    offset = 2 if dims is not None else 1
    head = " & " * (offset - 1) + "".join(f" & \\multicolumn{{{n}}}{{c}}{{{m}}}" for m in MARKS)
    lines.append(head + " \\\\")
    lines.append(" ".join(f"\\cmidrule(lr){{{offset + 1 + i * n}-{offset + (i + 1) * n}}}"
                          for i in range(len(MARKS))))
    lines.append("Embedding" + (" & Dim." if dims is not None else "")
                 + "".join(f" & {h}" for _ in MARKS for h in columns.values()) + " \\\\")
    lines.append("\\midrule")
    embs = [e for e in TABLE_EMBEDDINGS if any(e in values[(m, c)].index for m in MARKS for c in columns)]
    for emb in embs:
        if emb == (rule_before[0] if rule_before else None):
            lines.append("\\midrule")
        cells = [TABLE_EMBEDDINGS[emb]]
        if dims is not None:
            cells.append(dims.get(emb, "--"))
        for m in MARKS:
            for c in columns:
                col = values[(m, c)]
                std = stds[(m, c)].get(emb) if stds is not None else None
                cells.append(_fmt(col.get(emb, np.nan), col.max(), digits, std))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _dims(clustering):
    """'49', '48/50': size of each embedding on the two marks."""
    out = {}
    for emb, sub in clustering.groupby("embedding"):
        sizes = [str(int(sub.loc[sub["mark"] == m, "n_dims"].iloc[0])) for m in MARKS]
        out[emb] = sizes[0] if len(set(sizes)) == 1 else "/".join(sizes)
    return out


def summary_table(per_fold, clustering, model="logreg"):
    """Table I: balanced accuracy and macro-F1 of `model`, Leiden NMI / ARI, ASW."""
    stats = per_fold[per_fold["model"] == model].groupby(["mark", "embedding"])[
        ["balanced_accuracy", "macro_f1"]].mean()
    clus = clustering.set_index(["mark", "embedding"])
    columns = {"balanced_accuracy": "Bal.\\ acc.", "macro_f1": "F1", "NMI_leiden": "NMI",
               "ARI_leiden": "ARI", "ASW": "ASW"}
    values = {}
    for m in MARKS:
        for c in columns:
            src = stats if c in stats.columns else clus
            values[(m, c)] = src.loc[m, c]
    return _table(values, columns, dims=_dims(clustering))


def classifier_table(per_fold, metric="balanced_accuracy", with_std=False):
    """Table II: `metric` of the five classifiers (mean over the outer folds)."""
    g = per_fold.groupby(["mark", "model", "embedding"])[metric]
    mean, std = g.mean(), g.std()
    values = {(m, c): mean.loc[m, c] for m in MARKS for c in CLASSIFIERS}
    stds = {(m, c): std.loc[m, c] for m in MARKS for c in CLASSIFIERS} if with_std else None
    return _table(values, CLASSIFIERS, stds=stds)


def clustering_table(clustering):
    """Table III: unsupervised scores (ASW, KMeans and Leiden NMI / ARI)."""
    clus = clustering.set_index(["mark", "embedding"])
    columns = {"ASW": "ASW", "NMI_kmeans": "NMI$_\\text{KM}$", "ARI_kmeans": "ARI$_\\text{KM}$",
               "NMI_leiden": "NMI$_\\text{L}$", "ARI_leiden": "ARI$_\\text{L}$"}
    values = {(m, c): clus.loc[m, c] for m in MARKS for c in columns}
    return _table(values, columns)


def per_class_f1_table(predictions, model="logreg", embeddings=None):
    """Per-class F1 of `model` (rows: cell types by decreasing size; columns:
    embeddings, per mark). Best value of each row (per mark) in bold."""
    embeddings = embeddings or list(TABLE_EMBEDDINGS)
    p = predictions[predictions["model"] == model]
    f1 = {}
    for m in MARKS:
        for emb in embeddings:
            q = p[(p["mark"] == m) & (p["embedding"] == emb)]
            classes = np.sort(q["y_true"].unique())
            f1[(m, emb)] = pd.Series(f1_score(q["y_true"], q["y_pred"], labels=classes,
                                              average=None, zero_division=0), index=classes)
    sizes = p[(p["mark"] == MARKS[0]) & (p["embedding"] == embeddings[0])]["y_true"].value_counts()
    short = {e: TABLE_EMBEDDINGS[e].split()[0] + (f"$_{{{N_LATENT}}}$" if e in TRUNCATED else "")
             for e in embeddings}
    n = len(embeddings)
    lines = [f"\\begin{{tabular}}{{lr{('c' * n + ' ') * len(MARKS)}}}", "\\toprule",
             " & " + "".join(f" & \\multicolumn{{{n}}}{{c}}{{{m}}}" for m in MARKS) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + i * n}-{2 + (i + 1) * n}}}" for i in range(len(MARKS))),
             "Cell type & $n$" + "".join(f" & {short[e]}" for _ in MARKS for e in embeddings) + " \\\\",
             "\\midrule"]
    for cell_type, size in sizes.items():
        cells = [cell_type.replace("_", "\\_"), str(size)]
        for m in MARKS:
            row = [f1[(m, e)].get(cell_type, np.nan) for e in embeddings]
            cells += [_fmt(v, max(row), 2) for v in row]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_all_tables(out_dir=TABLES_DIR):
    """Write every table of the report from results/*.csv; return the written paths."""
    per_fold = pd.read_csv(RESULTS_DIR / "classification_per_fold.csv")
    clustering = pd.read_csv(RESULTS_DIR / "clustering_scores.csv")
    predictions = pd.read_csv(RESULTS_DIR / "classification_predictions.csv")
    tables = {
        "summary": summary_table(per_fold, clustering),
        "classifiers_bal_acc": classifier_table(per_fold, "balanced_accuracy"),
        "classifiers_bal_acc_std": classifier_table(per_fold, "balanced_accuracy", with_std=True),
        "classifiers_macro_f1": classifier_table(per_fold, "macro_f1", with_std=True),
        "clustering": clustering_table(clustering),
        "per_class_f1": per_class_f1_table(predictions),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, tex in tables.items():
        path = out_dir / f"{name}.tex"
        path.write_text("% Generated by report_tables.py from results/*.csv: do not edit by hand.\n" + tex)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for path in write_all_tables():
        print(path)
