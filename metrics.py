from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scib_metrics import silhouette_label
import harmonypy as hm
import numpy as np

def NMI_ARI(anndata, pred_key, true_key='cell_type') :
    """Compute NMI and ARI between predicted clusters and cell type (true_key)"""
    true = anndata.obs[true_key]
    pred = anndata.obs[pred_key]
    
    nmi = normalized_mutual_info_score(true, pred)
    ari = adjusted_rand_score(true, pred)
    
    return {'NMI' : float(nmi), 'ARI' : float(ari)}

def ASW(anndata, pred_key, rep='X_lsi') :
    """Compute ASW of the predicted clusters"""
    labels = np.asarray(anndata.obs[pred_key])
    asw = silhouette_label(X=anndata.obsm[rep], labels=labels)
    return float(asw)

def LISI(anndata, pred_key, rep='X_lsi') :
    """Compute mean LISI of the predicted clusters"""
    lisi = hm.compute_lisi(X=anndata.obsm[rep], metadata=anndata.obs, label_colnames=[pred_key])
    return float(np.mean(lisi))

def embedding_quality(anndata, rep='X_lsi', true_key='cell_type') :
    """Compute the quality of the embedding, independtly of clustering methods (only ASW)"""
    return {'ASW_types' : ASW(anndata, true_key, rep)}

def clust_score(anndata, pred_key, rep='X_lsi', true_key='cell_type', nmi_ari=True, asw=True, lisi=True, verbose=False) :
    """Compute the different clustering score (NMI, ARI, ASW, LISI), can be optional"""
    scores = {}
    if nmi_ari :
        scores = NMI_ARI(anndata, pred_key, true_key=true_key)
    if asw :
        scores['ASW'] = ASW(anndata, pred_key, rep=rep)
    if lisi :
        scores['Mean_LISI'] = LISI(anndata, pred_key, rep=rep)
    if verbose :
        print(f'Clustering score for {rep} data with {true_key} cell types :')
        print(' | '.join(f'{score} : {value:.3f}' for score, value in scores.items()))
    return scores