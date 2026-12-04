"""Build every embedding compared in the project, on the same preprocessed data.

All methods read the same matrix: raw read counts after bin merging
(BIN_FACTOR) and prevalence filtering (MIN_CELLS), see preprocessing.py.
They are stored side by side in each AnnData, so the evaluation only depends
on the obsm key:

    obsm["X_lsi"]          LSI, TF-IDF + SVD (dim_reduction.LSI)
    obsm["X_spectral"]     spectral embedding, snapatac2 (dim_reduction.spectral_embedding)
    obsm["X_peakvi"]       PeakVI latent mean (autoencoder.py)
    obsm["X_poissonvi"]    PoissonVI latent mean (autoencoder.py)
    obsm["X_lsi_20"], obsm["X_spectral_20"]
                           first N_LATENT dimensions of LSI / spectral, to
                           compare with the VAEs at equal size

Typical use:

    adatas = build_embeddings()          # {"H3K27ac": AnnData, "H3K27me3": AnnData}
"""
from config import (BIN_FACTOR, MIN_CELLS, MODELS_DIR, N_LATENT, N_LSI,
                    N_SPECTRAL, SEED)
from dim_reduction import LSI, spectral_embedding
from labels import group_cell_types
from loading import load_data
from preprocessing import preprocess
from split import add_folds

EMBEDDING_KEYS = ("X_lsi", "X_spectral", "X_peakvi", "X_poissonvi")
TRUNCATED_KEYS = (f"X_lsi_{N_LATENT}", f"X_spectral_{N_LATENT}")


def preprocess_all(raw_adatas, bin_factor=BIN_FACTOR, min_cells=MIN_CELLS):
    """{mark: raw AnnData} -> {mark: preprocessed AnnData} (merged and filtered bins)."""
    return {mark: preprocess(adata, bin_factor=bin_factor, min_cells=min_cells)
            for mark, adata in raw_adatas.items()}


def add_lsi(adatas, n_components=N_LSI):
    """Add obsm["X_lsi"] (and layers["tfidf"]) to every preprocessed AnnData."""
    for adata in adatas.values():
        LSI(adata, n_components=n_components)
    return adatas


def add_spectral(adatas, n_components=N_SPECTRAL, random_state=SEED):
    """Add obsm["X_spectral"] to every preprocessed AnnData.

    Computed on a copy because spectral_embedding converts X to float64 in
    place; only the embedding and its eigenvalues are copied back.
    """
    for adata in adatas.values():
        tmp = adata.copy()
        spectral_embedding(tmp, n_components=n_components,
                           random_state=random_state, verbose=False)
        adata.obsm["X_spectral"] = tmp.obsm["X_spectral"]
        adata.uns["spectral_eigenvalue"] = tmp.uns["spectral_eigenvalue"]
    return adatas


def add_vi(adatas, model_names=None, n_latent=N_LATENT, batch_key=None,
           save_dir=MODELS_DIR, retrain=False, seed=SEED, return_models=False):
    """Add the VAE embeddings (obsm["X_peakvi"], obsm["X_poissonvi"]).

    Models are reloaded from save_dir/<mark>/ if they exist (fast), trained and
    saved otherwise (see vi_embeddings.ipynb); retrain=True forces training.
    With batch_key (e.g. "sample") the keys get a "_batch" suffix.
    With return_models=True, returns (adatas, {(mark, model_name): model}).
    """
    # Imported here: LSI and spectral work without scvi-tools installed
    from autoencoder import VI_MODEL_NAMES, train_or_load_vi

    suffix = "_batch" if batch_key else ""
    models = {}
    for mark, adata in adatas.items():
        for name in model_names or VI_MODEL_NAMES:
            models[(mark, name)] = train_or_load_vi(
                adata, name, save_dir / mark, retrain=retrain, n_latent=n_latent,
                batch_key=batch_key, seed=seed, emb_key=f"X_{name}{suffix}",
            )
    return (adatas, models) if return_models else adatas


def add_truncated_embedding(adata, emb_key, n_dims=N_LATENT, new_key=None):
    """Add obsm[new_key] = first n_dims columns of obsm[emb_key]; return new_key.

    Columns of X_lsi and X_spectral are sorted by decreasing singular value /
    eigenvalue, so the first ones carry the most signal.
    """
    new_key = new_key or f"{emb_key}_{n_dims}"
    adata.obsm[new_key] = adata.obsm[emb_key][:, :n_dims]
    return new_key


def build_embeddings(raw_adatas=None, spectral=True, vi=True, truncated=True,
                     retrain=False):
    """Load the data (unless raw_adatas is given) and compute every embedding.

    Returns {mark: AnnData} with all embeddings in obsm, the grouped labels
    (obs["cell_type_grouped"]) and the cross-validation folds (obs["fold"]).
    """
    adatas = preprocess_all(raw_adatas if raw_adatas is not None else load_data())
    add_lsi(adatas)
    if spectral:
        add_spectral(adatas)
    if vi:
        add_vi(adatas, retrain=retrain)
    for adata in adatas.values():
        if truncated:
            for key in ("X_lsi", "X_spectral"):
                if key in adata.obsm:
                    add_truncated_embedding(adata, key)
        group_cell_types(adata, verbose=False)
        add_folds(adata)
    return adatas
