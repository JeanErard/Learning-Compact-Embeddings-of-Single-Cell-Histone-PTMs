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