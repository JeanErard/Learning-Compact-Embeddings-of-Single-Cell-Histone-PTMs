"""Deep generative embeddings of single-cell histone-mark counts (scvi-tools).

Two variational autoencoders (VAEs):

    "peakvi"    -> scvi.model.PEAKVI        Bernoulli likelihood on binarized counts
    "poissonvi" -> scvi.external.POISSONVI  Poisson likelihood on fragment counts

Both models take the same raw count matrix as the LSI (same merged bins, same
prevalence filtering, no TF-IDF) and are trained on all cells, unsupervised,
like the LSI. scvi holds out `train_size` of the cells internally as a
validation set, used only for early stopping on the validation ELBO; the
weights of the best validation epoch are restored at the end of training.

Typical use (see vi_embeddings.ipynb, or embeddings.add_vi for both marks):

    model = train_or_load_vi(adata, "peakvi", save_dir=MODELS_DIR / "H3K27ac")
    plot_history(model)
"""
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scvi
from scipy import sparse
from scvi.train import SaveCheckpoint

from config import N_LATENT, SEED


# ===== Catalogue =====
VI_MODELS = {
    "peakvi": scvi.model.PEAKVI,
    "poissonvi": scvi.external.POISSONVI,
}
VI_MODEL_NAMES = list(VI_MODELS)

# Input layer of each model (None = adata.X, i.e. the raw read counts).
# PeakVI's reconstruction loss only uses (x > 0) (Bernoulli), so the exact
# count values matter little. PoissonVI models the counts themselves and
# expects fragment counts, see add_fragment_layer.
INPUT_LAYER = {
    "peakvi": None,
    "poissonvi": "fragments",
}

# Default training settings (scvi defaults, written out explicitly for the report)
TRAIN_KWARGS = dict(
    max_epochs=500,              # upper bound; H3K27ac stops after ~150 epochs
    train_size=0.9,              # 10% of the cells kept as internal validation set
    early_stopping=True,         # scvi forces the validation reconstruction loss as criterion for PeakVI/PoissonVI
    early_stopping_patience=50,  # epochs without improvement before stopping
    check_val_every_n_epoch=1,   # validation ELBO computed every epoch
    batch_size=128,
    lr=1e-4,
)


# ===== Data checks =====
def check_counts(adata, layer=None):
    """Print a summary of the count matrix and return it as a dict.

    Read counts from paired-end CUT&Tag count both Tn5 insertions of a fragment,
    so most non-zero values are even (2, 4, ...). Fragment counts are mostly 1.
    """
    X = adata.layers[layer] if layer else adata.X
    values = X.data if sparse.issparse(X) else np.asarray(X).ravel()
    values = values[values != 0]
    summary = {
        "n_cells": adata.n_obs,
        "n_bins": adata.n_vars,
        "integers": bool(np.all(values == np.round(values))),
        "non_negative": bool(values.min() >= 0),
        "density": values.size / (adata.n_obs * adata.n_vars),
        "share_of_1": float(np.mean(values == 1)),
        "share_even": float(np.mean(values % 2 == 0)),
        "max": float(values.max()),
    }
    print(f"[{layer or 'X'}] {summary['n_cells']} cells x {summary['n_bins']} bins, "
          f"density={summary['density']:.3f}, integers={summary['integers']}, "
          f"value 1: {summary['share_of_1']:.0%}, even values: {summary['share_even']:.0%}, "
          f"max={summary['max']:.0f}")
    return summary


def add_fragment_layer(adata, layer="fragments"):
    """Add adata.layers[layer] = approximate fragment counts, ceil(reads / 2).

    Apply it AFTER merging bins: a fragment whose two ends fall into the same
    merged bin then counts exactly once.
    """
    scvi.data.reads_to_fragments(adata, fragment_layer=layer)
    return adata


# ===== Training / loading =====
def train_vi(adata, model_name, n_latent=N_LATENT, batch_key=None, seed=SEED,
             emb_key=None, save_dir=None, model_kwargs=None, train_kwargs=None):
    """Train one scvi model on adata and store its embedding in adata.obsm.

    Parameters
    ----------
    model_name : "peakvi" or "poissonvi" (see VI_MODELS)
    n_latent : dimension of the latent space (embedding)
    batch_key : column of adata.obs used as batch covariate (e.g. "sample"),
        None for no batch correction
    emb_key : key of adata.obsm for the embedding, default f"X_{model_name}"
    save_dir : if given, the model is saved in save_dir/emb_key (weights only,
        not the AnnData)
    model_kwargs, train_kwargs : passed to the model constructor / model.train,
        train_kwargs override TRAIN_KWARGS

    Returns the trained model (model.history holds the training curves).
    """
    model_cls = VI_MODELS[model_name]
    layer = INPUT_LAYER[model_name]
    emb_key = emb_key or f"X_{model_name}"
    if layer is not None and layer not in adata.layers:
        add_fragment_layer(adata, layer)

    scvi.settings.seed = seed
    model_cls.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = model_cls(adata, n_latent=n_latent, **(model_kwargs or {}))

    # Early stopping alone keeps the weights of the LAST epoch, after the model
    # has started to overfit. SaveCheckpoint reloads the weights of the epoch with
    # the best validation ELBO; checkpoints go to a temporary folder.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as ckpt_dir:
        best_ckpt = SaveCheckpoint(dirpath=ckpt_dir, monitor="elbo_validation",
                                   load_best_on_end=True)
        model.train(**{**TRAIN_KWARGS, **(train_kwargs or {})}, callbacks=[best_ckpt])

    # Posterior mean of q(z|x): deterministic embedding, one row per cell
    adata.obsm[emb_key] = model.get_latent_representation()

    if save_dir is not None:
        model.save(Path(save_dir) / emb_key, overwrite=True, save_anndata=False)
    return model


def load_vi(adata, model_name, save_dir, emb_key=None):
    """Reload a model saved by train_vi and store its embedding in adata.obsm.

    adata must contain the same bins as at training time (same preprocessing).
    """
    layer = INPUT_LAYER[model_name]
    emb_key = emb_key or f"X_{model_name}"
    if layer is not None and layer not in adata.layers:
        add_fragment_layer(adata, layer)

    model = VI_MODELS[model_name].load(Path(save_dir) / emb_key, adata=adata)
    adata.obsm[emb_key] = model.get_latent_representation()
    return model


def train_or_load_vi(adata, model_name, save_dir, retrain=False, **kwargs):
    """Load the saved model if it exists (and retrain is False), otherwise train it.

    kwargs are passed to train_vi. A saved model is only reloaded if it has the
    requested n_latent; otherwise an error asks to retrain.
    """
    emb_key = kwargs.get("emb_key") or f"X_{model_name}"
    if not retrain and (Path(save_dir) / emb_key / "model.pt").exists():
        print(f"Loading {emb_key} from {save_dir}")
        model = load_vi(adata, model_name, save_dir, emb_key=emb_key)
        n_latent = kwargs.get("n_latent", N_LATENT)
        if adata.obsm[emb_key].shape[1] != n_latent:
            raise ValueError(
                f"Saved {emb_key} has n_latent={adata.obsm[emb_key].shape[1]}, "
                f"not {n_latent}: use retrain=True"
            )
        return model
    return train_vi(adata, model_name, save_dir=save_dir, **kwargs)


# ===== Training curves =====
def plot_history(model, title=None, ax=None):
    """Plot the train and validation ELBO per epoch (model.history).

    scvi logs the negative ELBO (a loss: lower is better), averaged per cell,
    with the full KL term (no warm-up weight), so both curves are comparable.
    """
    hist = model.history
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["elbo_train"], label="train")
    if "elbo_validation" in hist:
        val = hist["elbo_validation"]["elbo_validation"]
        ax.plot(val, label="validation")
        best = val.idxmin()
        ax.axvline(best, color="grey", ls="--", lw=1, label=f"best epoch ({best})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative ELBO per cell")
    ax.set_title(title or type(model).__name__)
    ax.legend()
    return ax
