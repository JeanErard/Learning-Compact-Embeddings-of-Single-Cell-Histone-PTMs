"""Unsupervised scores of an embedding: how well does it recover the cell types?

Two families of scores, always computed against the annotated labels
(default: obs["cell_type_grouped"], the 18 classes also used for classification):

(a) Clusters vs annotated types -- depends on the clustering algorithm
    (cluster_agreement_scores). NMI and ARI between the annotated types and the
    clusters of KMeans and Leiden. Both algorithms are asked for as many
    clusters as there are types: k for KMeans, a resolution found by bisection
    for Leiden (clustering.leiden_match_k).

(b) Separation of the annotated types in the embedding itself -- no clustering
    (type_separation_scores).
    - ASW: silhouette width on the type labels (sklearn, Euclidean distance),
      in [-1, 1], higher is better.
    - cLISI: median Local Inverse Simpson Index of the type labels (harmonypy,
      perplexity 30). 1 means every neighbourhood holds a single type; lower is
      better. cLISI_norm = (n_types - cLISI) / (n_types - 1) maps it to [0, 1],
      higher is better (scib convention). It saturates at ~1 on these data, so
      it is kept in the CSV but not in the report table.

ASW and LISI are deliberately NOT computed on the cluster labels: the clusters
come from the same embedding (KMeans optimises compactness in that space), so
such scores would measure the clustering, not the biology.
"""
import time

import harmonypy as hm
import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)

from clustering import cluster
from config import LABEL_KEY, RESULTS_DIR, SEED
from dim_reduction import LSI
from labels import group_cell_types
from preprocessing import increase_bin_size, prevalence_filtering

CLUSTER_ALGOS = ("kmeans", "leiden")
CLUSTERING_CSV = RESULTS_DIR / "clustering_scores.csv"
GRID_CSV = RESULTS_DIR / "preprocessing_grid.csv"


def type_separation_scores(adata, emb_key, label_key=LABEL_KEY, perplexity=30):
    """
    (b) Separation of the annotated types in obsm[emb_key]: ASW and cLISI.
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding for which to compute ASW and cLISI.
    emb_key : string
        The key of the embedding in andata.obsm to use for computing the scores.
    label_key : string, optional
        The key in anndata.obs containing the annotated labels. Default is LABEL_KEY.
    perplexity : int, optional
        The perplexity parameter for computing LISI. Default is 30.
            
    Returns
    -------
    dict. 
        A dictionary containing the ASW and cLISI scores (including nomalized version of cLISI).
    """
    X = np.asarray(adata.obsm[emb_key], dtype=np.float64)
    labels = adata.obs[label_key].astype(str).to_numpy()
    n_types = len(np.unique(labels))

    # Compute ASW
    asw = silhouette_score(X, labels, metric="euclidean")
    
    # Compute cLISI (taking the median of LISI scores across all cells)
    lisi = hm.compute_lisi(X, pd.DataFrame({label_key: labels}), [label_key],
                           perplexity=perplexity)
    clisi = float(np.median(lisi))
    
    # Return the scores in a dictionary
    return {
        "ASW": float(asw),
        "cLISI": clisi,
        "cLISI_norm": (n_types - clisi) / (n_types - 1),
    }


def cluster_agreement_scores(adata, emb_key, label_key=LABEL_KEY, n_neighbors=15, seed=SEED,
                             algos=CLUSTER_ALGOS):
    """
    (a) NMI and ARI between the annotated types and KMeans / Leiden clusters (computing first the two clustering algorithms).

    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding for which to compute NMI and ARI.
    emb_key : string
        The key of the embedding in andata.obsm to use for computing the scores.
    label_key : string, optional
        The key in anndata.obs containing the annotated labels. Default is LABEL_KEY.
    n_neighbors : int, optional
        The number of neighbors to use for constructing the kNN graph (for Leiden clustering). Default is 15.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    algos : tuple of string, optional
        The clustering algorithms (KMeans and/or Leiden) to use for computing the scores. Default is CLUSTER_ALGOS.
            
    Returns
    -------
    dict
        A dictionary containing the NMI and ARI scores for each clustering algorithm, and additional information 
        on clustering (number of clusters and resolution for leiden).
    """
    n_types = adata.obs[label_key].nunique()
    
    # Run clustering algorithms (KMeans and Leiden), stored in adata.obs with keys prefixed by emb_key
    keys = cluster(adata, rep=emb_key, k=n_types, kmeans="kmeans" in algos,
                   leiden="leiden" in algos, n_neighbors=n_neighbors, match_k=True,
                   seed=seed, prefix=f"{emb_key}_", label_key=label_key)

    true = adata.obs[label_key].astype(str)
    scores = {}
    
    # Compute NMI and ARI for each clustering algorithm
    for algo in algos:
        pred = adata.obs[keys[algo]].astype(str)
        scores[f"NMI_{algo}"] = float(normalized_mutual_info_score(true, pred))
        scores[f"ARI_{algo}"] = float(adjusted_rand_score(true, pred))
        scores[f"n_clusters_{algo}"] = int(pred.nunique())
    if "leiden" in algos:
        scores["leiden_resolution"] = keys["resolution"]
    return scores


def score_embeddings(adatas, emb_keys, label_key=LABEL_KEY, seed=SEED, out_csv=CLUSTERING_CSV,
                     verbose=True):
    """
    Scores (a) and (b) for every embedding of every mark; one row per (mark, embedding).

    Parameters
    ----------
    adatas : dict of AnnData
        A dictionary with histone marks as keys and AnnData objects containing embeddings and clustering results as values.
    emb_keys : list of string
        The keys of the embeddings in andata.obsm to use for computing the clustering scores.
    label_key : string, optional
        The key in anndata.obs containing the annotated labels. Default is LABEL_KEY.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    out_csv : Path, optional
        The path to save the resulting scores as a CSV file. Default is CLUSTERING_CSV.
        If None, the scores are not saved to a file.
    verbose : bool, optional
        If True, prints the scores for each embedding. Default is True.
                
    Returns
    -------
    Dataframe
        A pandas DataFrame containing the scores (NMI, ARI, ASW, cLISI) for each embedding of each mark, 
        with additional data information (number of cells, number of types, number of dimensions, etc.).
    """
    rows = []
    for mark, adata in adatas.items():
        # Ensure to group cell types if not already done
        if label_key not in adata.obs:
            group_cell_types(adata, verbose=False)
        # Compute scores for each embedding key
        for emb_key in emb_keys:
            if emb_key not in adata.obsm:
                print(f"[{mark}] {emb_key} not found, skipped")
                continue
            t0 = time.time()
            row = {
                "mark": mark,
                "embedding": emb_key,
                "n_dims": adata.obsm[emb_key].shape[1],
                "n_cells": adata.n_obs,
                "n_types": adata.obs[label_key].nunique(),
                "seed": seed,
            }
            row.update(type_separation_scores(adata, emb_key, label_key))
            row.update(cluster_agreement_scores(adata, emb_key, label_key, seed=seed))
            row["time_s"] = round(time.time() - t0, 1)
            rows.append(row)
            if verbose:
                print(f"[{mark}] {emb_key:<14} ASW={row['ASW']:.3f}  ARI_leiden={row['ARI_leiden']:.3f}  "
                      f"NMI_leiden={row['NMI_leiden']:.3f}  ARI_kmeans={row['ARI_kmeans']:.3f}  "
                      f"({row['time_s']}s)")

    # Create a DataFrame and save to CSV
    df = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def preprocessing_grid(raw_adatas, bin_factors, min_cells_list, n_dims_list,
                       label_key=LABEL_KEY, seed=SEED, out_csv=GRID_CSV, verbose=True):
    """LSI scores over a grid of preprocessing settings, to justify BIN_FACTOR,
    MIN_CELLS and N_LSI (see data_and_preprocessing.ipynb).

    For each mark, bin factor and prevalence threshold, the LSI is computed once
    with max(n_dims_list) + 1 components (the depth component is removed); each
    size n of n_dims_list uses the first n remaining dimensions.
    Scores: ASW (b) and Leiden NMI / ARI (a).
    Note: the grid uses the cell-type labels, so the chosen setting is slightly
    favoured on these data (the VAEs reuse the same preprocessing, so the
    comparison between methods stays fair).
    
    Parameters
    ----------
    raw_adatas : dict of AnnData
        A dictionary with histone marks as keys and AnnData objects as values.
    bin_factors : list of int
        List of factor values to test to increase the bin size.
    min_cells_list : list of int
        List of minimum number of cell values to test for prevalence filtering.
    n_dims_list : list of int
        List of number of dimensions to test for LSI embeddings.
    label_key : string, optional
        The key in anndata.obs containing the annotated labels. Default is LABEL_KEY.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    out_csv : Path, optional
        The path to save the resulting clustering scores (LSI embedding on different preprocessing settings) as a CSV file. Default is GRID_CSV.
        If None, the scores are not saved to a file.
    verbose : bool, optional
        If True, prints the preprocessing information for each combination of parameters (+ print time to run). Default is True.
                    
    Returns
    -------
    Dataframe
        A pandas DataFrame containing the scores (ASW of LSI, NMI and ARI of Leiden) for each mark, 
        with preprocessing informations (bin factor, min cells, number of bins, number of dimensions, etc.).
    """
    n_max = max(n_dims_list)
    rows = []
    for mark, raw in raw_adatas.items():
        # Preprocess the raw data for each combination of bin factor and min_cells
        for bin_factor in bin_factors:
            binned = increase_bin_size(raw, bin_factor)
            for min_cells in min_cells_list:
                t0 = time.time()
                data = prevalence_filtering(binned, min_cells=min_cells, verbose=False)
                group_cell_types(data, verbose=False)
                # Compute LSI once with n_max + 1 components (the depth component is removed)
                LSI(data, n_components=n_max + 1, keep_tfidf=False)
                lsi = data.obsm["X_lsi"]
                # Continously decrease the number of dimensions to test each n in n_dims_list
                for n in n_dims_list:
                    data.obsm["X_grid"] = lsi[:, :n]
                    row = {"mark": mark, "bin_factor": bin_factor, "bin_size_kb": 0.5 * bin_factor,
                           "min_cells": min_cells, "n_bins": data.n_vars,
                           "n_dims": data.obsm["X_grid"].shape[1]}
                    # Compute the scores for the current embedding (LSI with n dimensions)
                    row["ASW"] = type_separation_scores(data, "X_grid", label_key)["ASW"]
                    row.update(cluster_agreement_scores(data, "X_grid", label_key, seed=seed,
                                                        algos=("leiden",)))
                    rows.append(row)
                if verbose:
                    print(f"[{mark}] bins x{bin_factor}, >= {min_cells} cells: {data.n_vars} bins "
                          f"({time.time() - t0:.0f}s)")
    # Create a DataFrame and save to CSV
    df = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df
