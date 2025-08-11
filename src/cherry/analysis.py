# analysis.py — with registry

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple, Union, Callable, Any
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Optional PoreSpy
try:
    import porespy as ps
    _HAS_PSPY = True
except Exception:
    _HAS_PSPY = False


# ============== Registry ==============

METHOD_REGISTRY: Dict[str, Callable[..., Any]] = {}

def register(name: str, *, aliases: Optional[Sequence[str]] = None):
    """Decorator to register analysis functions under a canonical name + aliases (case-insensitive)."""
    def _wrap(fn: Callable[..., Any]):
        METHOD_REGISTRY[name.lower()] = fn
        if aliases:
            for a in aliases:
                METHOD_REGISTRY[str(a).lower()] = fn
        return fn
    return _wrap

def available_methods(prefix: Optional[str] = None) -> List[str]:
    """List available method names. Filter by prefix (e.g., 'minkowski_', 'two_point_')."""
    keys = sorted({k for k in METHOD_REGISTRY.keys()})
    if prefix:
        pref = prefix.lower()
        keys = [k for k in keys if k.startswith(pref)]
    return keys

def apply(method_name: str, /, *args, **kwargs) -> Any:
    """Apply a registered analysis by name and return its result (arrays/tuples/dicts)."""
    fn = METHOD_REGISTRY.get(method_name.lower())
    if fn is None:
        raise KeyError(f"Unknown method '{method_name}'. Try one of: {', '.join(available_methods())}")
    return fn(*args, **kwargs)


# ============== Helpers ==============

def _infer_dim(arr: np.ndarray) -> int:
    if arr.ndim in (3, 4):  # (N,H,W[,C])
        return 2
    if arr.ndim in (4, 5):  # (N,D,H,W[,C])
        return 3
    raise ValueError(f"Unsupported rank {arr.ndim} for dataset.")

def _has_channel(arr: np.ndarray) -> bool:
    return arr.ndim in (4, 5) and (arr.ndim % 2 == 0)

def _iter_samples(data: np.ndarray, per_channel: bool = False):
    if not (_has_channel(data) and per_channel):
        for i in range(data.shape[0]):
            yield (i,), data[i]
    else:
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                yield sl, data[sl]

def _as_binary(x: np.ndarray, phase: Optional[int]) -> np.ndarray:
    if phase is None:
        return x.astype(bool) if x.dtype == bool else (x != 0)
    return (x == phase)


# ============== Phase fractions and histograms ==============

@register("phase_fractions", aliases=["stats_phase_fractions"])
def phase_fractions(
    data: np.ndarray,
    *,
    labels: Optional[Sequence[int]] = None,
    per_channel: bool = False,
) -> np.ndarray:
    if labels is None:
        labels = np.unique(data).tolist()
    labels = list(labels)
    K = len(labels)

    out: List[np.ndarray] = []
    for _, img in _iter_samples(data, per_channel=per_channel):
        total = img.size
        counts = np.array([(img == lab).sum(dtype=np.int64) for lab in labels], dtype=np.float64)
        out.append(counts / total if total else np.zeros(K, dtype=np.float64))
    arr = np.stack(out, axis=0)
    if per_channel and _has_channel(data):
        return arr.reshape(data.shape[0], data.shape[-1], K)
    return arr

@register("histogram")
def histogram(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    bins: int = 256,
    range: Optional[Tuple[float, float]] = None,
    density: bool = False,
    per_channel: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute histogram of intensities (or binary phase) for each sample.
    
    Parameters
    ----------
    data : np.ndarray
        Input dataset.
    phase : int or None
        If given, mask the dataset to only include this phase before histogramming.
    bins : int
        Number of bins.
    range : (float, float), optional
        Value range for the histogram.
    density : bool
        Normalize to form a probability density.
    per_channel : bool
        Compute separately for each channel if data has channels.
    
    Returns
    -------
    hist : np.ndarray
        Histogram counts (or densities) with shape (N[, C], bins).
    bin_edges : np.ndarray
        The edges of the bins.
    """
    all_hist = []
    bin_edges = None

    for _, img in _iter_samples(data, per_channel=per_channel):
        arr = _as_binary(img, phase) if phase is not None else img
        h, e = np.histogram(arr, bins=bins, range=range, density=density)
        all_hist.append(h)
        if bin_edges is None:
            bin_edges = e

    hist_arr = np.stack(all_hist, axis=0)
    if per_channel and _has_channel(data):
        hist_arr = hist_arr.reshape(data.shape[0], data.shape[-1], -1)
    return hist_arr, bin_edges


# ============== Minkowski (each function) ==============

@register("minkowski_volume_fraction")
def minkowski_volume_fraction(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    per_channel: bool = False,
) -> np.ndarray:
    vals = [ _as_binary(img, phase).mean(dtype=np.float64) for _, img in _iter_samples(data, per_channel=per_channel) ]
    arr = np.asarray(vals)
    if per_channel and _has_channel(data):
        return arr.reshape(data.shape[0], data.shape[-1])
    return arr

@register("minkowski_surface_area")
def minkowski_surface_area(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    voxel_size: Union[float, Tuple[float, ...]] = 1.0,
    per_channel: bool = False,
) -> np.ndarray:
    dim = _infer_dim(data)
    if _HAS_PSPY:
        def _area(mask: np.ndarray) -> float:
            return ps.metrics.surface_area(mask, voxel_size=voxel_size) if dim == 3 else ps.metrics.perimeter(mask, voxel_size=voxel_size)
    else:
        from skimage import measure
        def _area(mask: np.ndarray) -> float:
            if dim == 2:
                return measure.perimeter(mask.astype(np.uint8))
            spacing = voxel_size if isinstance(voxel_size, tuple) else (voxel_size,)*3
            verts, faces, *_ = measure.marching_cubes(mask.astype(np.uint8), level=0.5, spacing=spacing)
            tris = verts[faces]
            a = np.linalg.norm(tris[:,1]-tris[:,0], axis=1)
            b = np.linalg.norm(tris[:,2]-tris[:,0], axis=1)
            c = np.linalg.norm(tris[:,2]-tris[:,1], axis=1)
            s = 0.5*(a+b+c)
            return np.sum(np.sqrt(np.maximum(s*(s-a)*(s-b)*(s-c), 0.0)))
    vals = [ _area(_as_binary(img, phase)) for _, img in _iter_samples(data, per_channel=per_channel) ]
    arr = np.asarray(vals, dtype=np.float64)
    if per_channel and _has_channel(data):
        return arr.reshape(data.shape[0], data.shape[-1])
    return arr

@register("minkowski_euler_characteristic")
def minkowski_euler_characteristic(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    per_channel: bool = False,
    connectivity: int = 1,
) -> np.ndarray:
    if _HAS_PSPY:
        f = lambda m: ps.metrics.euler_number(m, connectivity=connectivity)
    else:
        try:
            from skimage.measure import euler_number as _e2d
        except Exception:
            _e2d = None
        def f(m):
            if m.ndim == 2 and _e2d is not None:
                return int(_e2d(m))
            lab, _ = ndi.label(m, structure=np.ones((3,)*m.ndim, bool))
            return int(lab.max())
    vals = [ f(_as_binary(img, phase)) for _, img in _iter_samples(data, per_channel=per_channel) ]
    arr = np.asarray(vals, dtype=np.int64)
    if per_channel and _has_channel(data):
        return arr.reshape(data.shape[0], data.shape[-1])
    return arr


# ============== Metrics (names per porespy doc) ==============

@register("chord_length_distribution", aliases=["cld"])
def chord_length_distribution(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    axis: Optional[int] = None,
    bins: int = 10,
    L_avg: bool = False,
    per_channel: bool = False,
):
    dim = _infer_dim(data)
    directions = tuple(range(dim)) if axis is None else (axis,)

    if _HAS_PSPY:
        def _one(mask, ax):
            h, edges = ps.metrics.chord_length_distribution(mask, axis=ax, bins=bins, L_avg=False)
            return h, edges
    else:
        def _one(mask, ax):
            x = np.moveaxis(mask, ax, -1).reshape(-1, mask.shape[ax])
            lengths = []
            for row in x:
                r = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
                starts = np.where(r == 1)[0]
                ends = np.where(r == -1)[0]
                lengths.extend((ends - starts).tolist())
            if len(lengths) == 0:
                edges = np.linspace(0.5, bins+0.5, bins+1)
                return np.zeros(bins, dtype=np.int64), edges
            lengths = np.asarray(lengths, dtype=np.int64)
            maxlen = int(lengths.max())
            edges = np.linspace(0.5, maxlen + 0.5, bins + 1)
            h, _ = np.histogram(lengths, bins=edges)
            return h.astype(np.int64), edges

    H: List[np.ndarray] = []
    E = None
    Ls: List[np.ndarray] = []
    for _, img in _iter_samples(data, per_channel=per_channel):
        mask = _as_binary(img, phase)
        per_axes = []
        Lavg_axes = []
        for ax in directions:
            h, e = _one(mask, ax)
            per_axes.append(h)
            if L_avg:
                centers = 0.5 * (e[:-1] + e[1:])
                total = h.sum()
                Lavg_axes.append((centers * h).sum() / total if total > 0 else 0.0)
            if E is None:
                E = e
        H.append(np.stack(per_axes, axis=0))
        if L_avg:
            Ls.append(np.asarray(Lavg_axes, dtype=np.float64))
    H = np.stack(H, axis=0)
    if axis is not None:
        H = H[:, 0, :]
    if L_avg:
        L_arr = np.stack(Ls, axis=0) if Ls else np.zeros(H.shape[:-1], dtype=np.float64)
        return H, np.asarray(E), L_arr
    return H, np.asarray(E)

@register("lineal_path_distribution", aliases=["lpd"])
def lineal_path_distribution(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    axis: Optional[int] = None,
    bins: int = 10,
    per_channel: bool = False,
):
    dim = _infer_dim(data)
    directions = tuple(range(dim)) if axis is None else (axis,)

    _ps_fn = None
    if _HAS_PSPY:
        _ps_fn = getattr(ps.metrics, "lineal_path_distribution", None)
        if _ps_fn is None:
            _ps_fn = getattr(ps.metrics, "lineal_path_function", None)

    if _ps_fn is not None:
        def _one(mask, ax):
            vals = _ps_fn(mask, axis=ax)
            Lmax = len(vals) - 1
            edges = np.linspace(0.5, Lmax + 0.5, bins + 1)
            centers = np.arange(1, Lmax + 1)
            h, e = np.histogram(centers, bins=edges, weights=vals[1:])
            return h.astype(np.float64), e
    else:
        def _one(mask, ax):
            x = np.moveaxis(mask, ax, -1).reshape(-1, mask.shape[ax])
            L = x.shape[-1]
            lens = np.unique(np.linspace(1, max(2, L // 4), num=bins, dtype=int))
            probs = []
            for k in lens:
                c = np.cumsum(x, axis=-1)
                s = c[..., k:] - np.concatenate([np.zeros_like(c[..., :1]), c[..., :-k]], axis=-1)
                ok = (s == k)
                probs.append(ok.any(axis=-1).mean())
            edges = np.concatenate([lens - 0.5, [lens[-1] + 0.5]])
            return np.asarray(probs, dtype=np.float64), edges

    H: List[np.ndarray] = []
    E = None
    for _, img in _iter_samples(data, per_channel=per_channel):
        mask = _as_binary(img, phase)
        per_axes = []
        for ax in directions:
            h, e = _one(mask, ax)
            per_axes.append(h)
            if E is None:
                E = e
        H.append(np.stack(per_axes, axis=0))
    H = np.stack(H, axis=0)
    if axis is not None:
        H = H[:, 0, :]
    return H, np.asarray(E)

@register("pore_size_distribution", aliases=["psd"])
def pore_size_distribution(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    bins: int = 10,
    log: bool = True,
    r_max: Optional[float] = None,
    per_channel: bool = False,
):
    if _HAS_PSPY:
        def _one(mask):
            return ps.metrics.pore_size_distribution(mask, bins=bins, log=log, r_max=r_max)
    else:
        def _one(mask):
            dt = ndi.distance_transform_edt(mask)
            r = dt.ravel()
            if r_max is not None:
                r = r[r <= r_max]
            if log:
                r_pos = r[r > 0]
                if r_pos.size == 0:
                    edges = np.logspace(-3, 0, bins + 1)
                else:
                    edges = np.logspace(np.log10(max(r_pos.min(), 1e-6)), np.log10(r_pos.max()), bins + 1)
            else:
                edges = np.linspace(0, r.max() if r.size else 1.0, bins + 1)
            h, e = np.histogram(r, bins=edges)
            return h.astype(np.int64), e
    H: List[np.ndarray] = []
    E = None
    for _, img in _iter_samples(data, per_channel=per_channel):
        h, e = _one(_as_binary(img, phase))
        H.append(h)
        if E is None:
            E = e
    return np.stack(H, axis=0), np.asarray(E)

@register("porosity")
def porosity(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    per_channel: bool = False,
) -> np.ndarray:
    vals = [ _as_binary(img, phase).mean(dtype=np.float64) for _, img in _iter_samples(data, per_channel=per_channel) ]
    arr = np.asarray(vals, dtype=np.float64)
    if per_channel and _has_channel(data):
        return arr.reshape(data.shape[0], data.shape[-1])
    return arr

@register("radial_density_distribution", aliases=["rdf"])
def radial_density_distribution(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    r_max: Optional[int] = None,
    bins: int = 10,
    per_channel: bool = False,
):
    if _HAS_PSPY and hasattr(ps.metrics, "radial_density_distribution"):
        def _one(mask):
            r, rho = ps.metrics.radial_density_distribution(mask, r_max=r_max, bins=bins)
            return rho, r
    else:
        def _one(mask):
            shp = mask.shape
            ctr = tuple(s // 2 for s in shp)
            coords = np.meshgrid(*[np.arange(s) for s in shp], indexing='ij')
            dist = np.sqrt(sum((coords[d] - ctr[d])**2 for d in range(mask.ndim)))
            r_max_loc = int(min(dist.max(), r_max if r_max is not None else dist.max()))
            edges = np.linspace(0, r_max_loc, bins + 1)
            rho = []
            for bi in range(bins):
                shell = (dist >= edges[bi]) & (dist < edges[bi+1])
                m = mask[shell]
                rho.append(m.mean() if m.size else 0.0)
            return np.asarray(rho, dtype=np.float64), edges
    RHO: List[np.ndarray] = []
    R = None
    for _, img in _iter_samples(data, per_channel=per_channel):
        rho, r = _one(_as_binary(img, phase))
        RHO.append(rho)
        if R is None:
            R = r
    return np.stack(RHO, axis=0), np.asarray(R)

@register("two_point_correlation", aliases=["s2"])
def two_point_correlation(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    r_max: Optional[int] = None,
    bins: int = 10,
    per_channel: bool = False,
):
    if _HAS_PSPY and hasattr(ps.metrics, "two_point_correlation"):
        def _one(mask):
            r, s2 = ps.metrics.two_point_correlation(mask, r_max=r_max, bins=bins)
            edges = np.linspace(r.min(), r.max(), bins + 1) if r.size else np.linspace(0, 1, bins + 1)
            h, _ = np.histogram(r, bins=edges, weights=s2)
            c, _ = np.histogram(r, bins=edges)
            return np.divide(h, np.maximum(c, 1), dtype=np.float64), edges
    else:
        def _one(mask):
            f = mask.astype(np.float32)
            mu = f.mean()
            g = f - mu
            dim = mask.ndim
            rev = g[(slice(None, None, -1),)*dim]
            ac = fftconvolve(g, rev, mode='full') / f.size + mu*mu
            center = tuple(s//2 for s in ac.shape)
            coords = np.meshgrid(*[np.arange(s) for s in ac.shape], indexing='ij')
            dist = np.sqrt(sum((coords[d] - center[d])**2 for d in range(dim)))
            r_max_loc = int(min(dist.max(), (r_max if r_max is not None else min(center))))
            edges = np.linspace(0, r_max_loc, bins + 1)
            s2b = np.zeros(bins, dtype=np.float64)
            for bi in range(bins):
                shell = (dist >= edges[bi]) & (dist < edges[bi+1])
                vals = ac[shell]
                s2b[bi] = vals.mean() if vals.size else 0.0
            return s2b, edges
    S2: List[np.ndarray] = []
    E = None
    for _, img in _iter_samples(data, per_channel=per_channel):
        s2, e = _one(_as_binary(img, phase))
        S2.append(s2)
        if E is None:
            E = e
    return np.stack(S2, axis=0), np.asarray(E)

@register("two_point_correlation_fft", aliases=["s2_fft"])
def two_point_correlation_fft(data: np.ndarray, **kwargs):
    return two_point_correlation(data, **kwargs)

@register("two_point_correlation_parallel", aliases=["s2_parallel"])
def two_point_correlation_parallel(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    r_max: Optional[int] = None,
    bins: int = 10,
    per_channel: bool = False,
):
    if _HAS_PSPY and hasattr(ps.metrics, "two_point_correlation_parallel"):
        def _one(mask):
            r, s2 = ps.metrics.two_point_correlation_parallel(mask, r_max=r_max, bins=bins)
            edges = np.linspace(r.min(), r.max(), bins + 1) if r.size else np.linspace(0, 1, bins + 1)
            h, _ = np.histogram(r, bins=edges, weights=s2)
            c, _ = np.histogram(r, bins=edges)
            return np.divide(h, np.maximum(c, 1), dtype=np.float64), edges
    else:
        def _one(mask):
            s2, e = two_point_correlation(mask[None, ...], phase=None, r_max=r_max, bins=bins)[0][0], \
                    two_point_correlation(mask[None, ...], phase=None, r_max=r_max, bins=bins)[1]
            return s2, e
    S2: List[np.ndarray] = []
    E = None
    for _, img in _iter_samples(data, per_channel=per_channel):
        s2, e = _one(_as_binary(img, phase))
        S2.append(s2)
        if E is None:
            E = e
    return np.stack(S2, axis=0), np.asarray(E)

@register("two_point_correlation_serial", aliases=["s2_serial"])
def two_point_correlation_serial(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    r_max: Optional[int] = None,
    bins: int = 10,
    per_channel: bool = False,
):
    if _HAS_PSPY and hasattr(ps.metrics, "two_point_correlation_serial"):
        def _one(mask):
            r, s2 = ps.metrics.two_point_correlation_serial(mask, r_max=r_max, bins=bins)
            edges = np.linspace(r.min(), r.max(), bins + 1) if r.size else np.linspace(0, 1, bins + 1)
            h, _ = np.histogram(r, bins=edges, weights=s2)
            c, _ = np.histogram(r, bins=edges)
            return np.divide(h, np.maximum(c, 1), dtype=np.float64), edges
    else:
        def _one(mask):
            s2, e = two_point_correlation(mask[None, ...], phase=None, r_max=r_max, bins=bins)[0][0], \
                    two_point_correlation(mask[None, ...], phase=None, r_max=r_max, bins=bins)[1]
            return s2, e
    S2: List[np.ndarray] = []
    E = None
    for _, img in _iter_samples(data, per_channel=per_channel):
        s2, e = _one(_as_binary(img, phase))
        S2.append(s2)
        if E is None:
            E = e
    return np.stack(S2, axis=0), np.asarray(E)


# ============== Connectivity ==============

@register("connectivity_function", aliases=["connectivity"])
def connectivity_function(
    data: np.ndarray,
    *,
    phase: Optional[int] = None,
    per_channel: bool = False,
) -> np.ndarray:
    dim = _infer_dim(data)
    def _percolates(mask: np.ndarray, axis: int) -> bool:
        struct = np.ones((3,)*mask.ndim, bool)
        lbl, n = ndi.label(mask, structure=struct)
        if n == 0:
            return False
        low = [slice(None)]*mask.ndim; high = [slice(None)]*mask.ndim
        low[axis] = 0; high[axis] = -1
        ids_low = np.unique(lbl[tuple(low)]); ids_high = np.unique(lbl[tuple(high)])
        return np.intersect1d(ids_low[ids_low>0], ids_high[ids_high>0]).size > 0

    out: List[np.ndarray] = []
    for _, img in _iter_samples(data, per_channel=per_channel):
        mask = _as_binary(img, phase)
        out.append(np.array([_percolates(mask, ax) for ax in range(dim)], dtype=bool))
    return np.stack(out, axis=0)


# ============== MDS embeddings (data only) ==============

@register("mds_embeddings", aliases=["mds"])
def mds_embeddings(
    datasets: Dict[str, np.ndarray],
    *,
    n_components: int = 2,
    per_channel: bool = False,
    flatten_spatial: bool = True,
    pre_embed: Optional[int] = 64,
    standardize: bool = True,
    random_state: int = 42,
    method: str = "classical",        # 'classical' | 'sklearn' | 'landmark'
    landmark_ratio: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    feats: List[np.ndarray] = []
    labs: List[str] = []
    for key, arr in datasets.items():
        if _has_channel(arr) and per_channel:
            C = arr.shape[-1]
            for i in range(arr.shape[0]):
                for c in range(C):
                    x = arr[(i,) + (slice(None),)*(arr.ndim-2) + (c,)]
                    feats.append((x.reshape(-1) if flatten_spatial else x).astype(np.float32))
                    labs.append(key)
        else:
            for i in range(arr.shape[0]):
                x = arr[i]
                feats.append((x.reshape(-1) if flatten_spatial else x).astype(np.float32))
                labs.append(key)
    X = np.vstack([f if f.ndim==1 else f.reshape(1, -1) for f in feats])
    if standardize:
        X = StandardScaler().fit_transform(X)
    if isinstance(pre_embed, int) and 0 < pre_embed < X.shape[1]:
        X = PCA(n_components=pre_embed, random_state=random_state).fit_transform(X)

    M = X.shape[0]

    def _classical_mds(X):
        G = X @ X.T
        sq = np.diag(G).reshape(-1, 1)
        D2 = sq + sq.T - 2.0 * G
        n = D2.shape[0]
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ D2 @ J
        w, V = np.linalg.eigh(B)
        idx = np.argsort(w)[::-1][:n_components]
        return (V[:, idx] * np.sqrt(np.maximum(w[idx], 0.0))).astype(np.float32)

    if method == "classical":
        coords = _classical_mds(X)
    elif method == "sklearn":
        from sklearn.manifold import MDS
        coords = MDS(n_components=n_components, random_state=random_state, dissimilarity='euclidean', n_init=1).fit_transform(X).astype(np.float32)
    elif method == "landmark":
        L = max(5, int(landmark_ratio * M))
        rng = np.random.default_rng(random_state)
        idx = rng.choice(M, size=L, replace=False)
        LX = X[idx]
        G_LL = LX @ LX.T
        d2_LL = np.diag(G_LL).reshape(-1,1) + np.diag(G_LL).reshape(1,-1) - 2*G_LL
        J_L = np.eye(L) - np.ones((L, L))/L
        B_L = -0.5 * J_L @ d2_LL @ J_L
        wL, VL = np.linalg.eigh(B_L)
        k = min(n_components, L-1)
        sel = np.argsort(wL)[::-1][:k]
        wL = np.maximum(wL[sel], 1e-8)
        VL = VL[:, sel]
        G_XL = X @ LX.T
        d2_XL = np.diag(X @ X.T).reshape(-1,1) + np.diag(G_LL).reshape(1,-1) - 2*G_XL
        one = np.ones((M,1))
        H = np.eye(M) - one @ (one.T / M)
        B_XL = -0.5 * H @ (d2_XL - d2_XL.mean(axis=0, keepdims=True) - d2_XL.mean(axis=1, keepdims=True) + d2_XL.mean())
        coords = (B_XL @ VL) / np.sqrt(wL)
        coords = coords.astype(np.float32)
    else:
        raise ValueError("method must be 'classical', 'sklearn', or 'landmark'.")

    return coords, np.asarray(labs, dtype=object)
