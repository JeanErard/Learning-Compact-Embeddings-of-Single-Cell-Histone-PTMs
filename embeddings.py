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
    """
    Process the anndata from all marks (merged and filtered bins).
    
    Parameters
    ----------
    raw_adatas : dict of AnnData
        A dictionary with histone marks as keys and AnnData objects as values.
    bin_factor : int, optional
        The factor by which to increase the bin size. If 1, no merging is done. Default is BIN_FACTOR.
    min_cells : int, optional
        Minimum number of cells in which a bin must be non-zero to be kept. Default is MIN_CELLS.
        
    Returns
    -------
    dict of AnnData
        A dictionary with histone marks as keys and preprocessed AnnData objects as values.
    """
    return {mark: preprocess(adata, bin_factor=bin_factor, min_cells=min_cells)
            for mark, adata in raw_adatas.items()}


def add_lsi(adatas, n_components=N_LSI):
    """
    Compute LSI embeddings (store in obsm["X_lsi"], and TF-IDF in layers["tfidf"]) for every preprocessed AnnData.
    
    Parameters
    ----------
    adatas : dict of AnnData
        A dictionary with histone marks as keys and preprocessed AnnData objects as values.
    n_components : int, optional
        Number of LSI components to compute. Default is N_LSI.
            
    Returns
    -------
    dict of AnnData
        The same AnnData objects, with the LSI embedding in obsm["X_lsi"] (TF-IDF in layers["tfidf"]).
    """
    for adata in adatas.values():
        LSI(adata, n_components=n_components)
    return adatas


def add_spectral(adatas, n_components=N_SPECTRAL, random_state=SEED):
    """
    Compute spectral embeddings (store in obsm["X_spectral"], eigenvalues in uns["spectral_eigenvalue"]) for every preprocessed AnnData.
    Computed on a copy because spectral_embedding converts X to float64 inplace; only the embedding and its eigenvalues are copied back.
    
    Parameters
    ----------
    adatas : dict of AnnData
        A dictionary with histone marks as keys and preprocessed AnnData objects as values.
    n_components : int, optional
        Number of spectral components to compute. Default is N_SPECTRAL.
    random_state : int, optional
        Random seed for reproducibility. Default is SEED.
                
    Returns
    -------
    dict of AnnData
        The same AnnData objects, with the spectral embedding in obsm["X_spectral"] (eigenvalues in uns["spectral_eigenvalue"]).
    """
    for adata in adatas.values():
        # avoid converting X to float64 inplace
        tmp = adata.copy()
        spectral_embedding(tmp, n_components=n_components,
                           random_state=random_state, verbose=False)
        adata.obsm["X_spectral"] = tmp.obsm["X_spectral"]
        adata.uns["spectral_eigenvalue"] = tmp.uns["spectral_eigenvalue"]
    return adatas


def add_vi(adatas, model_names=None, n_latent=N_LATENT, batch_key=None,
           save_dir=MODELS_DIR, retrain=False, seed=SEED, return_models=False):
    """
    Add the VAE embeddings (obsm["X_peakvi"], obsm["X_poissonvi"]).
    Models are reloaded from save_dir/<mark>/ if they exist (fast), trained and
    saved otherwise (see vi_embeddings.ipynb); retrain=True forces training.
    With batch_key (e.g. "sample") the keys get a "_batch" suffix.
    With return_models=True, returns (adatas, {(mark, model_name): model}).
    
    Parameters
    ----------
    adatas : dict of AnnData
        A dictionary with histone marks as keys and preprocessed AnnData objects as values.
    model_names : list of string, optional
        List of model names to use (train or load). If None, uses all available models (PEAKVI, POISSONVI).
    n_latent : int, optional
        Number of latent dimensions for the VAE. Default is N_LATENT.
    batch_key : string, optional
        Key in adata.obs to use for batch correction. If provided, the embeddings will have a "_batch" suffix. Default is None.
    save_dir : string, optional
        Directory to save or load the trained models. Default is MODELS_DIR.
    retrain : bool, optional
        If True, retrains the models even if they exist in save_dir. Default is False
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    return_models : bool, optional
        If True, returns a tuple (adatas, models) where models is a dictionary with keys (mark, model_name) and values the trained models. Default is False.
                    
    Returns
    -------
    dict of AnnData
        The updated AnnData objects with the new embeddings.
        If return_models is True, also returns a dictionary of trained models.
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
    """
    Add obsm[new_key] = first n_dims columns of obsm[emb_key].
    Columns of X_lsi and X_spectral are sorted by decreasing singular value /
    eigenvalue, so the first ones carry the most signal.
    
    Parameters
    ----------
    adata : AnnData
        The AnnData object with the embedding to truncate.
    emb_key : string
        The key in adata.obsm of the embedding to truncate
    n_dims : int, optional
        Number of dimensions of the truncated embedding. Default is N_LATENT.
    new_key : string, optional
        The key in adata.obsm to store the truncated embedding. If not provided, a default key will be used (based on emb_key and n_dims).
                    
    Returns
    -------
    string
        The key in adata.obsm of the truncated embedding.
    """
    new_key = new_key or f"{emb_key}_{n_dims}"
    adata.obsm[new_key] = adata.obsm[emb_key][:, :n_dims]
    return new_key


def build_embeddings(raw_adatas=None, spectral=True, vi=True, truncated=True,
                     retrain=False):
    """
    Load the data (unless raw_adatas is given), preprocess it (using basic configs from config.py), and compute every embedding (LSI, spectral, PEAKVI, POISSONVI).
    LSI embeddings are always computed first. In addition, cell types are grouped (obs["cell_type_grouped"]) and cross-validation folds are added (obs["fold"]).
    
    Parameters
    ----------
    raw_adatas : dict of AnnData, optional
        A dictionary with histone marks as keys and raw AnnData objects (500 bp bins, as returned by loading.load_data()) as values;
        they are preprocessed here. If not provided, the data will be loaded using loading.load_data().
    spectral : bool, optional
        If True, computes the spectral embedding. Default is True.
    vi : bool, optional
        If True, computes the PEAKVI and POISSONVI embeddings. Default is True.
    truncated : bool, optional
        If True, computes truncated embeddings for LSI and spectral embeddings. Default is True.
    retrain : bool, optional
        If True, retrains the VAE models (PEAKVI and POISSONVI). Default is False.

    Returns
    -------
    dict of AnnData
        A dictionary with histone marks as keys and AnnData objects with all embeddings in obsm as values. 
        The obs["cell_type_grouped"] and obs["fold"] are also added.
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
