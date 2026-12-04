from pathlib import Path

from dim_reduction import dim_red_pipeline, LSI, spectral_embedding


def add_embeddings_LSI(H3K27ac_ad, H3K27me3_ad):

    H3K27ac_ad = dim_red_pipeline(
        H3K27ac_ad,
        bin_factor=100,
        nbre_cells=50,
        method=LSI,
        parameters={'n_components' : 50}
    )

    H3K27me3_ad = dim_red_pipeline(
        H3K27me3_ad,
        bin_factor=100,
        nbre_cells=50,
        method=LSI,
        parameters={'n_components' : 50}
    )

    return H3K27ac_ad, H3K27me3_ad

def add_embeddings_spectral(H3K27ac_ad, H3K27me3_ad, random_state = 42):

    H3K27ac_ad = dim_red_pipeline(
        H3K27ac_ad,
        bin_factor=100,
        nbre_cells=50,
        method=spectral_embedding,
        parameters={'n_components' : 50, 'random_state' : random_state}
    )

    H3K27me3_ad = dim_red_pipeline(
        H3K27me3_ad,
        bin_factor=100,
        nbre_cells=50,
        method=spectral_embedding,
        parameters={'n_components' : 50, 'random_state' : random_state}
    )

    return H3K27ac_ad, H3K27me3_ad


def add_embeddings_VI(H3K27ac_ad, H3K27me3_ad, model_names=None, n_latent=None,
                      batch_key=None, save_dir="scvi_models", retrain=False, seed=0,
                      return_models=False):
    """Add the scvi embeddings (PeakVI, PoissonVI) to both marks.

    Call it on the AnnData returned by add_embeddings_LSI: the models use the
    same raw count matrix as the LSI (same bins, same filtering).
    Adds adata.obsm["X_peakvi"] and adata.obsm["X_poissonvi"]
    (["X_peakvi_batch"], ... with batch_key), to be evaluated with
    evaluate_all(adata, emb_key="X_peakvi").

    Models are reloaded from save_dir/<mark>/ if they exist (fast), trained and
    saved otherwise (see vi_embeddings.ipynb). retrain=True forces training.
    With return_models=True, also returns {(mark, model_name): model}.
    """
    # Imported here so that add_embeddings_LSI works without scvi-tools installed
    from autoencoder import N_LATENT, VI_MODEL_NAMES, train_or_load_vi

    model_names = model_names or VI_MODEL_NAMES
    n_latent = n_latent or N_LATENT
    suffix = "_batch" if batch_key else ""

    models = {}
    for mark, adata in [("H3K27ac", H3K27ac_ad), ("H3K27me3", H3K27me3_ad)]:
        for name in model_names:
            models[(mark, name)] = train_or_load_vi(
                adata, name, Path(save_dir) / mark, retrain=retrain,
                n_latent=n_latent, batch_key=batch_key, seed=seed,
                emb_key=f"X_{name}{suffix}",
            )

    if return_models:
        return H3K27ac_ad, H3K27me3_ad, models
    return H3K27ac_ad, H3K27me3_ad
