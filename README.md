# Learning Compact Embeddings of Single-Cell Histone PTMs

EPFL CS-433 Machine Learning, Project 2 (ML4Science).

**Question.** Given single-cell CUT&Tag counts of a histone mark on fixed genome
bins, does a compact deep generative embedding (**PeakVI**, **PoissonVI**,
scvi-tools) recover the annotated cell types as well as a linear baseline
(**LSI**: TF-IDF + truncated SVD) and a graph-based baseline (**spectral
embedding**, snapatac2)?

The two marks, **H3K27ac** (active promoters and enhancers) and **H3K27me3**
(Polycomb repression), are profiled in the same 4 805 cells of the juvenile
mouse brain (Bartosovic & Castelo-Branco, Nature Biotechnology 2023) and are
analysed separately.

## Main result

![Summary table](figures/summary_table.png)

- LSI and spectral recover the 18 annotated cell types almost perfectly with a
  linear classifier (balanced accuracy 0.97 to 0.98 on both marks).
- The VAEs stay below them on every score. The gap is small on H3K27ac
  (PoissonVI: balanced accuracy 0.956, Leiden ARI 0.871) and large on H3K27me3
  (PoissonVI: 0.867 and 0.629, against 0.972 and 0.894 for the LSI).
- The gap is not due to the smaller size of the VAE embeddings: cut to the same
  20 dimensions, LSI and spectral perform about as well as with all their
  dimensions (within one standard deviation, or better).

The full analysis is in [`results.ipynb`](results.ipynb).

## Repository layout

| File | Role |
|---|---|
| `config.py` | Every setting in one place (paths, seed, bins, filtering, embedding sizes, folds), each with its justification |
| `loading.py` | Loads the count matrices and metadata into one AnnData per mark |
| `preprocessing.py` | Bin merging (500 bp to 50 kb) and prevalence filtering |
| `labels.py` | Merges the 24 annotated types into the 18 classes used everywhere |
| `dim_reduction.py` | LSI (TF-IDF + SVD, depth component removed) and spectral embedding |
| `autoencoder.py` | Training and reloading of PeakVI and PoissonVI (scvi-tools) |
| `embeddings.py` | `build_embeddings()`: computes or reloads every embedding of both marks |
| `split.py` | Stratified outer folds, identical for every embedding |
| `classification.py` | Nested cross-validation of 5 classifiers, with a CSV cache |
| `clustering.py` | KMeans, Leiden (resolution matched to the number of types) and UMAP |
| `clustering_scores.py` | NMI / ARI of the clusters, ASW / LISI of the types, preprocessing grid |
| `figures.py` | Every figure and the summary table of the report |
| `download_models.py` | Downloads the trained VAEs (see below) |
| `vi_embeddings.ipynb` | Trains the four VAEs and shows their learning curves |
| `results.ipynb` | Main results: classification, clustering, summary table, UMAPs, error analysis |
| `data_and_preprocessing.ipynb` | Data description and justification of the preprocessing (optional) |
| `results/`, `figures/` | CSV tables and PNG figures produced by the notebooks |

## Installation

Tested on Ubuntu with Python 3.12 and an NVIDIA RTX A500 GPU (4 GB). A GPU is
only useful to train the VAEs; everything else runs on CPU. snapatac2 has no
Windows package, so the spectral embedding requires Linux or macOS.

```bash
conda env create -f environment.yml
conda activate histone
```

`environment.yml` pins the exact versions that produced the results. Note that
pandas must stay below 3 (`pandas==2.3.3`), which snapatac2 2.10 requires.

## Data

The data (~126 MB) are not in the repository. They were provided by the project
supervisors as a folder named `Learning-Compact-Embeddings-of-Single-Cell-Histone-PTMs_Data`, available here:
[Google Drive](https://drive.google.com/drive/folders/1fRk1m01px6ygcyxwn18k3p5GivE7500C?usp=sharing).

They come from the nano-CUT&Tag profiling of the juvenile mouse brain in
Bartosovic M. & Castelo-Branco G., *Multimodal chromatin profiling using
nanobody-based single-cell CUT&Tag*, Nature Biotechnology 41, 794–805 (2023),
[doi:10.1038/s41587-022-01535-4](https://doi.org/10.1038/s41587-022-01535-4).
The folder holds the H3K27ac and H3K27me3 counts of this study, exported on
fixed 500 bp genome bins, with the authors' cell-type annotation.

Place its content in a folder `Data/` at the root of the repository:

```
Data/
  manifest.json         # Dataset description and statistics
  metadata.csv          # cell_id, cell_type, sample, ...
  cells.txt             # cell barcodes, in the row order of the matrices
  H3K27ac/
    counts.npz          # cells x 500 bp bins, scipy sparse, read counts
    bins.npz            # chromosome, start and end of each bin
  H3K27me3/
    counts.npz
    bins.npz
```

## Trained models

The four trained VAEs (~390 MB) are attached to the GitHub Release
[`models-v1`](https://github.com/JeanErard/Learning-Compact-Embeddings-of-Single-Cell-Histone-PTMs/releases/tag/models-v1)
(file `scvi_models.tar.gz`). To download and unpack them into `scvi_models/`:

```bash
python download_models.py
```

Alternatively, `vi_embeddings.ipynb` retrains them (about 10 minutes on a GPU,
much longer on CPU). The models only match the preprocessing set in
`config.py`; after changing `BIN_FACTOR` or `MIN_CELLS`, retrain them.

## Reproducing the results

Run the notebooks from the repository root, with the `histone` kernel:

1. `vi_embeddings.ipynb`: trains the four VAEs, or reloads them if they are in
   `scvi_models/` (about 10 minutes on a GPU).
2. `results.ipynb`: computes every score and figure of the report (about
   15 minutes the first time, mostly for the nested cross-validation).
3. `data_and_preprocessing.ipynb` (optional, about 10 minutes): describes the
   data and justifies the bin size, the prevalence filter and the number of LSI
   components.

The classification results are cached in `results/classification_*.csv`, so
`results.ipynb` reuses the committed results and only computes what is missing.
**To recompute everything from scratch, delete `results/classification_*.csv`.**

## Method in short

- **Preprocessing (shared by every method).** The 500 bp bins are merged into
  50 kb bins, and the bins that are non-zero in fewer than 50 cells are removed
  (42 440 bins for H3K27ac, 26 664 for H3K27me3).
- **LSI.** TF-IDF, then truncated SVD with 50 components; the component
  correlated with sequencing depth is removed (49 dimensions).
- **Spectral embedding.** snapatac2, cosine similarity graph; the trivial
  eigenvector is removed (48 to 50 dimensions).
- **PeakVI / PoissonVI.** 20-dimensional VAEs. PeakVI models whether a bin is
  non-zero; PoissonVI models fragment counts (read counts divided by two, since
  each paired-end fragment yields two reads). The weights of the epoch with the
  best validation ELBO are kept.
- **Supervised evaluation.** Nested cross-validation (5 outer folds, 3 inner
  folds for the hyperparameters) of logistic regression, kNN, RBF SVM, MLP and
  random forest; balanced accuracy over the 18 classes.
- **Unsupervised evaluation.** NMI and ARI between the annotated types and
  KMeans / Leiden clusters (18 clusters), silhouette width (ASW) of the types.

## Reproducibility

- The main preprocessing parameters, embedding dimensions and cross-validation
  settings are centralised in `config.py`, together with their justification.
- Classifier hyperparameters are selected through nested cross-validation
  (5 outer folds and 3 inner folds).
- A single seed (`SEED = 0` in `config.py`) controls randomness across
  dimensionality reduction, VAE training, data splitting, classification,
  clustering and UMAP.
- Software dependencies and versions are pinned in `environment.yml`.
- VAEs retrained on different hardware or library versions may produce
  slightly different embeddings due to non-deterministic GPU computations.
- The released pretrained models allow the reported results to be reproduced
  without retraining the VAEs.
