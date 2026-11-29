import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import scanpy as sc

def clustering(anndata, Kmeans=True, leiden=True, visualization=False, random_state=42, type_obs='X_lsi', resolution=1, cell_type='cell_type') :
    labels = anndata.obs[cell_type]
    nbre_type = len(np.unique(labels))
    colors = [cell_type]
    if Kmeans:
        kmeans = KMeans(n_clusters=nbre_type, random_state=42)
        anndata.obs['Kmeans'] = kmeans.fit_predict(anndata.obsm[type_obs])
        colors.append('Kmeans')
    if leiden :
        sc.pp.neighbors(anndata, use_rep=type_obs, key_added='nn_lsi')
        sc.tl.leiden(anndata, resolution=resolution, key_added='leiden', neighbors_key='nn_lsi')
        colors.append('leiden')
    if visualization :
        sc.tl.umap(anndata, neighbors_key='nn_lsi')
        sc.pl.umap(anndata, color=colors)
        
def compute_neighbors(anndata, rep='X_lsi', n_neighbors=15, metric='euclidean', seed=0, key=None) :
    """Nearest neighbors distance matrix stocked in key"""
    key = key or f'nn_{rep}'
    sc.pp.neighbors(anndata, use_rep=rep, n_neighbors=n_neighbors, metric=metric, key_added=key)
    return key

def run_kmeans(anndata, rep='X_lsi', k=None, key='kmeans', seed=0, true_key='cell_type', n_init=10) :
    """Run K-means on obsm[rep]"""
    if k is None :
        k = anndata.obs[true_key].nunique()
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(anndata.obsm[rep])
    anndata.obs[key] = pd.Categorical(km.labels_.astype(str))   
    return key

def run_leiden(anndata, neighbors_key, resolution=1.0, key='leiden', seed=0) :
    """Leiden clustering on neighboring graph"""
    sc.tl.leiden(anndata, resolution=resolution, key_added=key, neighbors_key=neighbors_key, flavor='igraph', n_iterations=2, directed=False)
    return key

def leiden_match_k(anndata, k, neighbors_key, seed=0, min_res=0.05, max_res=5, max_iter=15) :
    """Dichotomy search for the best resolution for leiden, such at the number of cluster matches the number of cell types (k)"""
    best_res, best_gap = None, np.inf
    for _ in range(max_iter) :
        mid_value = (min_res+max_res) / 2
        run_leiden(anndata, neighbors_key, resolution=mid_value, key='leiden_test_res', seed=seed)
        n_clust = anndata.obs['leiden_test_res'].nunique()
        if abs(n_clust-k) < best_gap :
            best_res, best_gap = mid_value, abs(n_clust-k)
        if n_clust == k :
            break
        min_res, max_res = (mid_value, max_res) if n_clust < k else (min_res, mid_value)
        del anndata.obs['leiden_test_res']
        return best_res
    
def cluster(anndata, rep='X_lsi', k=None, kmeans=True, leiden=True, n_neighbors=15, metric='euclidean', resolution=1.0, match_k=False, seed=0, prefix=None, true_key='cell_type') :
    """Compute kmeans and/or leiden stored in obs[prefix + 'kmeans'] and obs[prefix + 'leiden']"""
    if k is None :
        k = anndata.obs[true_key].nunique()
    if prefix is None :
        prefix = f'{rep}'
    out_keys = {}
    if kmeans:
        out_keys['kmeans'] = run_kmeans(anndata, rep=rep, k=k, key=prefix + 'kmeans', seed=seed, true_key=true_key)
    if leiden :
        nn_key = compute_neighbors(anndata, rep=rep, n_neighbors=n_neighbors, metric=metric, seed=seed)
        if match_k :
            resolution = leiden_match_k(anndata, k, nn_key, seed=seed)
        out_keys['leiden'] = run_leiden(anndata, nn_key, resolution=resolution, key=prefix + 'leiden', seed=seed)
        out_keys['nn_key'] = nn_key
        out_keys['resolution'] = float(resolution)
    return out_keys

def umap_visualisation(anndata, colors, rep='X_lsi', neighbors_key=None, seed=0) :
    """Compute/plot UMAP for different clustering methods"""
    nn_key = neighbors_key or f'nn_{rep}'
    if nn_key not in anndata.uns :
        raise ValueError(f'{nn_key} graph not found : need to call cluster() or compute_neighbors() before.')
    sc.tl.umap(anndata, neighbors_key=nn_key)
    sc.pl.umap(anndata, color=colors)
    