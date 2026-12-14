"""Download the four trained VAEs (PeakVI, PoissonVI x 2 marks) into scvi_models/.

The models (~390 MB) are too large for Git, so they are attached to a GitHub
Release of this repository. Usage, from the project root:

    python download_models.py

Nothing is downloaded if the four models are already there. Without this
script, vi_embeddings.ipynb retrains them (about 10 minutes on a GPU).
The models only match the preprocessing of config.py (BIN_FACTOR, MIN_CELLS):
need to be retrained if it changes.
"""
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from config import MARKS, MODELS_DIR, ROOT

RELEASE_URL = ("https://github.com/JeanErard/Learning-Compact-Embeddings-of-Single-Cell-Histone-PTMs"
               "/releases/download/models-v1/scvi_models.tar.gz")
SHA256 = "8db2622988d89101d6fd6317388509af3d7c951fca9348b2109feefa12df3822"
MODEL_NAMES = ("X_peakvi", "X_poissonvi")


def expected_models():
    """Paths of the four model files."""
    return [MODELS_DIR / mark / name / "model.pt" for mark in MARKS for name in MODEL_NAMES]


def sha256(path, chunk_size=1 << 20):
    """Compute the SHA-256 hash of a file in chunk.
    
    Parameters
    ----------
    path : Path
        The path to the target file.
    chunk_size : int, optional
        Size of each read chunk in bytes. Default is 1 [MB] (1 << 20).
    
    Returns
    -------
    string
        The 64-character hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _progress(n_blocks, block_size, total, step=50e6):
    """Print the downloaded size every `step` bytes (urlretrieve calls this every block).
    
    Parameters
    ----------
    n_blocks : int
        The number of block already transferred.
    block_size : int
        Size of each block in bytes.
    total : int
        Total size of the file in bytes (-1 if unknown).
    step : float, optional
        Interval in bytes between progress prints. Default is 50 MB (50e6).
        
    Returns
    -------
    None. Prints the fraction trasnferred after each 'step'.
    """
    done = min(n_blocks * block_size, total) if total > 0 else n_blocks * block_size
    if n_blocks * block_size // step != (n_blocks - 1) * block_size // step or done == total:
        print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)


def download_models(url=RELEASE_URL, checksum=SHA256):
    """Download the archive, check its SHA-256 and extract it into the project root.
    
    Parameters
    ----------
    url : string, optional
        The URL of the model archive to downlaoad. Default is RELEASE_URL.
    checksum : string, optional
        The expected SHA-256 hash of the archive. Default is SHA256.
            
        Returns
        -------
        None. The four models are in MODEL_DIR.
    """
    missing = [p for p in expected_models() if not p.exists()]
    if not missing:
        print(f"All models already in {MODELS_DIR}, nothing to do.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "scvi_models.tar.gz"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, archive, reporthook=_progress)
        if sha256(archive) != checksum:
            sys.exit("Checksum mismatch: the downloaded archive is corrupted or not the expected one.")
        with tarfile.open(archive) as tar:
            # filter="data" refuses absolute paths and paths leaving ROOT
            tar.extractall(ROOT, filter="data")

    still_missing = [p for p in expected_models() if not p.exists()]
    if still_missing:
        sys.exit(f"Missing after extraction: {[str(p) for p in still_missing]}")
    print(f"The four models are in {MODELS_DIR}.")


if __name__ == "__main__":
    download_models()
