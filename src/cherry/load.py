from pathlib import Path
import numpy as np
import logging

try:
    import tifffile
except ImportError:
    tifffile = None


def _normalize_rank(arr: np.ndarray, dim: int, expand_missing_dims: bool) -> np.ndarray:
    """
    Enforce array rank given the data dimensionality (2D or 3D).

    For dim==2: allowed ranks are 3 (N,H,W) or 4 (N,H,W,C).
    For dim==3: allowed ranks are 4 (N,D,H,W) or 5 (N,D,H,W,C).

    If expand_missing_dims is True and the array is missing ONLY the leading
    sample dimension, add axis 0. We do NOT invent/insert channel dims.
    """
    if dim not in (2, 3):
        raise ValueError(f"`dim` must be 2 or 3, got {dim}")

    allowed = {dim + 1, dim + 2}
    nd = arr.ndim

    if nd in allowed:
        return arr

    # Missing only the leading sample dimension?
    # For 2D: nd in {2,3} => add axis 0
    # For 3D: nd in {3,4} => add axis 0
    missing_batch_ok = nd in {dim, dim + 1}

    if expand_missing_dims and missing_batch_ok:
        return np.expand_dims(arr, axis=0)

    # Build a helpful message
    want = "3 or 4" if dim == 2 else "4 or 5"
    raise ValueError(
        f"Invalid array rank {nd} for {dim}D data. "
        f"Expected rank {want}. "
        f"Set expand_missing_dims=True to auto-add a leading sample dimension "
        f"when rank is {dim} or {dim+1}."
    )


def load_single_file(file_path, *, dim: int, npz_key=None,
                     allow_pickle=False, mmap_mode=None,
                     expand_missing_dims: bool = True):
    """
    Load one data file as a numpy array and enforce rank constraints.

    Supports: .npy, .npz, and (single-file) .tif/.tiff (multi-frame aware).
    TIFFs are NOT considered datasets; this function is the only place they’re allowed.

    Parameters
    ----------
    dim : int
        2 for 2D (H,W[,C]) data, 3 for 3D (D,H,W[,C]) data.
        After normalization, shapes must be:
          - 2D: (N,H,W) or (N,H,W,C)
          - 3D: (N,D,H,W) or (N,D,H,W,C)
    expand_missing_dims : bool
        If True, add a leading batch/sample axis when it’s the only thing missing.
    """
    p = Path(file_path)
    suffix = p.suffix.lower()

    if suffix == ".npy":
        arr = np.load(p, allow_pickle=allow_pickle, mmap_mode=mmap_mode)

    elif suffix == ".npz":
        with np.load(p, allow_pickle=allow_pickle) as z:
            keys = list(z.keys())
            if not keys:
                raise ValueError(f"{p} is an empty .npz archive.")
            key = npz_key if npz_key is not None else keys[0]
            if key not in z:
                raise KeyError(f"Key '{key}' not in {p}. Available: {keys}")
            arr = z[key]

    elif suffix in (".tif", ".tiff"):
        if tifffile is None:
            raise ImportError(
                "tifffile is required to read TIFFs. Install it with `pip install tifffile`."
            )
        # tifffile.imread returns:
        #  - (T,H,W) for multi-page gray
        #  - (T,H,W,C) for multi-page color
        #  - (H,W) or (H,W,C) for single page
        arr = tifffile.imread(str(p))
        # Normalize to our rank rules (adds leading sample axis if missing)
        arr = _normalize_rank(arr, dim=dim, expand_missing_dims=expand_missing_dims)
        logger.info("Loaded TIFF %s with shape %s.", p, arr.shape)
        return arr

    else:
        raise ValueError(f"Unsupported file type: {p.suffix} (expected .npy, .npz, or .tif/.tiff)")

    # Enforce/normalize dimensions for npy/npz as well
    arr = _normalize_rank(arr, dim=dim, expand_missing_dims=expand_missing_dims)
    logger.info("Loaded %s with shape %s.", p, arr.shape)
    return arr


def load_dataset(dataset, *, dim: int, num_samples: int = 100,
                 npz_key=None, allow_pickle=False, mmap_mode=None,
                 recursive=False, sort_files=True, stack=True,
                 expand_missing_dims: bool = True, logger=logging.getLogger(__name__)):
    """
    Load a dataset from either a directory of .npy/.npz files or a single .npy/.npz file.

    IMPORTANT: TIFF files are NOT datasets and are rejected here.

    Rank rules (after optional expansion of missing leading batch dim):
      - dim==2  -> rank 3 or 4
      - dim==3  -> rank 4 or 5
    """
    dataset_path = Path(dataset["path"])

    if dataset_path.is_dir():
        pattern = "**/*.np*" if recursive else "*.np*"
        files = [f for f in dataset_path.glob(pattern)
                 if f.suffix.lower() in (".npy", ".npz")]  # TIFFs explicitly excluded

        if sort_files:
            files = sorted(files)

        if not files:
            raise FileNotFoundError(f"No .npy/.npz files found in {dataset_path}")

        selected = files[:num_samples]
        data = []
        for f in selected:
            try:
                arr = load_single_file(
                    f, dim=dim, npz_key=npz_key,
                    allow_pickle=allow_pickle, mmap_mode=mmap_mode,
                    expand_missing_dims=expand_missing_dims
                )
            except Exception as e:
                raise RuntimeError(f"Failed to load {f}: {e}") from e
            data.append(arr)

        if stack:
            shapes = {tuple(a.shape) for a in data}
            if len(shapes) != 1:
                details = ", ".join({str(s) for s in list(shapes)[:5]})
                raise ValueError(
                    "Cannot stack arrays with differing shapes: "
                    f"{details} (unique shapes: {len(shapes)}). "
                    "Set stack=False to return a list instead."
                )
            out = np.stack(data, axis=0)
            logger.info(
                "Loaded %d samples of shape %s from %s.",
                out.shape[0], out.shape[1:], dataset_path
            )
            return out

        logger.info(
            "Loaded %d arrays (not stacked) from %s. Example shape: %s",
            len(data), dataset_path, getattr(data[0], "shape", None)
        )
        return data

    # Single-file path: only .npy/.npz are allowed here for datasets
    suffix = dataset_path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        raise ValueError(
            "TIFF files are not supported as datasets. "
            "Use `load_single_file(..., dim=...)` directly for TIFFs."
        )
    if suffix not in (".npy", ".npz"):
        raise ValueError(
            f"Unsupported dataset file type: {suffix}. Expected .npy or .npz."
        )

    arr = load_single_file(
        dataset_path, dim=dim, npz_key=npz_key,
        allow_pickle=allow_pickle, mmap_mode=mmap_mode,
        expand_missing_dims=expand_missing_dims
    )

    # `num_samples` slices along the leading sample axis
    if not isinstance(num_samples, (int, np.integer)) or num_samples < 0:
        raise ValueError(f"num_samples must be a non-negative int, got {num_samples}")

    sliced = arr if num_samples == 0 else arr[:num_samples]
    logger.info(
        "Loaded %d items of shape %s from %s.",
        sliced.shape[0], sliced.shape[1:], dataset_path
    )
    return sliced
