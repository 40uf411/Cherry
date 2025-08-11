# processing.py — registry + standardized naming (class_function)

from __future__ import annotations
from typing import Callable, Dict, Optional, Sequence, Tuple, Union, List
import logging
import numpy as np

from scipy.ndimage import (
    gaussian_filter,
    uniform_filter,
    convolve,
    distance_transform_edt,
    binary_opening as _binary_opening,
    binary_closing as _binary_closing,
    binary_fill_holes as _binary_fill_holes,
    binary_propagation,
)

logger = logging.getLogger(__name__)

# Optional scikit-image (for bilateral/NLM; structuring elements if available)
try:
    from skimage import restoration as _skr
except Exception:
    _skr = None

try:
    from skimage.morphology import ball as _ball, disk as _disk, cube as _cube, square as _square
except Exception:
    _ball = _disk = _cube = _square = None


ArrayLike = np.ndarray


# =========================
# Registry infrastructure
# =========================

METHOD_REGISTRY: Dict[str, Callable[..., ArrayLike]] = {}

def register(name: str, *, aliases: Optional[List[str]] = None):
    """
    Decorator to register a function under a canonical name plus optional aliases.
    Names are case-insensitive in lookup.
    """
    def _wrap(fn: Callable[..., ArrayLike]):
        METHOD_REGISTRY[name.lower()] = fn
        if aliases:
            for a in aliases:
                METHOD_REGISTRY[a.lower()] = fn
        return fn
    return _wrap

def available_methods(prefix: Optional[str] = None) -> List[str]:
    """List registered method names (optionally filter by class prefix like 'filtering_')."""
    keys = sorted(set(METHOD_REGISTRY.keys()))
    if prefix:
        prefix = prefix.lower() + "_"
        keys = [k for k in keys if k.startswith(prefix)]
    return keys

def apply(method_name: str, data: ArrayLike, /, **kwargs) -> ArrayLike:
    """
    Apply a registered method by name.
    Example: apply("filtering_gaussian", x, sigma=1.0)
    """
    fn = METHOD_REGISTRY.get(method_name.lower())
    if fn is None:
        raise KeyError(
            f"Unknown method '{method_name}'. "
            f"Available: {', '.join(available_methods())}"
        )
    return fn(data, **kwargs)


# =========================
# Minimal shape utilities
# =========================

def infer_sample_dim(arr: ArrayLike) -> int:
    """Return 2 or 3 depending on whether samples are 2D (3/4D stack) or 3D (4/5D stack)."""
    if not isinstance(arr, np.ndarray):
        raise TypeError("Expected a numpy array.")
    if arr.ndim in (3, 4):
        return 2
    if arr.ndim in (4, 5):
        return 3
    raise ValueError(f"Unsupported array rank {arr.ndim}. Expected 3/4 (2D) or 4/5 (3D).")

def has_channel_axis(arr: ArrayLike) -> bool:
    """Channel-last convention: rank even (4 for 2D stack, 5 for 3D stack)."""
    dim = infer_sample_dim(arr)
    return arr.ndim == (dim + 2)


# =====================================
# Intensity windowing & percentile clip
# =====================================

@register("intensity_windowing", aliases=["windowing", "intensity_window"])
def intensity_windowing(
    data: ArrayLike,
    window: Tuple[float, float],
    *,
    rescale_to: Optional[Tuple[float, float]] = None,
    clip: bool = True,
) -> ArrayLike:
    """
    Apply absolute intensity window [lo, hi]; optional rescale to a range after clipping.
    """
    lo, hi = window
    if hi <= lo:
        raise ValueError("window must have lo < hi")
    out = data.astype(np.float32, copy=False)
    if clip:
        out = np.clip(out, lo, hi)
    if rescale_to is not None:
        a, b = rescale_to
        if b == a:
            raise ValueError("rescale_to bounds must differ")
        out = (out - lo) / (hi - lo)
        out = out * (b - a) + a
    return out


@register("intensity_percentile_clipping", aliases=["percentile_clip", "robust_normalize"])
def intensity_percentile_clipping(
    data: ArrayLike,
    pmin: float = 1.0,
    pmax: float = 99.0,
    *,
    mode: str = "global",
    rescale_to: Optional[Tuple[float, float]] = (0.0, 1.0),
) -> ArrayLike:
    """
    Percentile-based clipping; modes: 'global', 'per_sample', 'per_channel'.
    """
    if not (0 <= pmin < pmax <= 100):
        raise ValueError("percentiles must satisfy 0 <= pmin < pmax <= 100")

    def _clip_rescale(x: ArrayLike) -> ArrayLike:
        lo, hi = np.percentile(x, [pmin, pmax])
        x = np.clip(x, lo, hi)
        if rescale_to is not None:
            a, b = rescale_to
            if b == a:
                raise ValueError("rescale_to bounds must differ")
            if hi == lo:
                return np.full_like(x, a, dtype=np.float32)
            x = (x - lo) / (hi - lo)
            x = x * (b - a) + a
        return x.astype(np.float32, copy=False)

    if mode == "global":
        return _clip_rescale(data)

    if mode == "per_sample":
        out = np.empty_like(data, dtype=np.float32)
        for i in range(data.shape[0]):
            out[i] = _clip_rescale(data[i])
        return out

    if mode == "per_channel":
        if not has_channel_axis(data):
            raise ValueError("per_channel mode requires a channel-last array")
        out = np.empty_like(data, dtype=np.float32)
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                out[(i,) + (slice(None),) * (data.ndim - 2) + (c,)] = _clip_rescale(
                    data[(i,) + (slice(None),) * (data.ndim - 2) + (c,)]
                )
        return out

    raise ValueError("mode must be 'global', 'per_sample', or 'per_channel'.")


# ======================
# Smoothing / filtering
# ======================

@register("filtering_gaussian", aliases=["gaussian"])
def filtering_gaussian(
    data: ArrayLike,
    sigma: Union[float, Sequence[float]],
    *,
    per_channel: bool = True,
) -> ArrayLike:
    """
    Gaussian smoothing over spatial axes only.
    """
    dim = infer_sample_dim(data)
    has_c = has_channel_axis(data)

    def _sigma_tuple(sig):
        if np.isscalar(sig):
            sig = [float(sig)] * dim
        sig = list(sig)
        if len(sig) != dim:
            raise ValueError(f"sigma must have length {dim} for {dim}D data")
        parts = []
        if dim == 3:
            parts.append(sig[0])       # D
            parts.extend(sig[1:])      # H, W
        else:
            parts.extend(sig)          # H, W
        if has_c:
            parts.append(0.0 if per_channel else float(np.mean(sig)))
        return tuple(parts)

    st = _sigma_tuple(sigma)
    out = np.empty_like(data, dtype=np.float32)
    for i in range(data.shape[0]):
        out[i] = gaussian_filter(data[i], sigma=st, mode="nearest")
    return out


@register("filtering_mean", aliases=["box", "mean"])
def filtering_mean(
    data: ArrayLike,
    size: int,
    *,
    per_channel: bool = True,
) -> ArrayLike:
    """
    Mean (box) filter over spatial axes only, odd kernel size.
    """
    if size <= 0:
        raise ValueError("size must be a positive integer")
    dim = infer_sample_dim(data)
    has_c = has_channel_axis(data)
    sz = []
    if dim == 3:
        sz.append(size)  # D
    sz.extend([size, size])  # H,W
    if has_c:
        sz.append(1 if per_channel else size)

    out = np.empty_like(data, dtype=np.float32)
    for i in range(data.shape[0]):
        out[i] = uniform_filter(data[i], size=tuple(sz), mode="nearest")
    return out


@register("filtering_custom_convolution", aliases=["convolve", "custom_kernel"])
def filtering_custom_convolution(
    data: ArrayLike,
    kernel: ArrayLike,
    *,
    per_channel: bool = True,
) -> ArrayLike:
    """
    Convolve with a custom spatial kernel (2D or 3D).
    """
    dim = infer_sample_dim(data)
    has_c = has_channel_axis(data)
    kshape = kernel.shape
    if (dim == 2 and len(kshape) != 2) or (dim == 3 and len(kshape) != 3):
        raise ValueError(f"kernel must be {dim}D; got {kshape}")

    out = np.empty_like(data, dtype=np.float32)
    if has_c and per_channel:
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                out[(i,) + (slice(None),) * (data.ndim - 2) + (c,)] = convolve(
                    data[(i,) + (slice(None),) * (data.ndim - 2) + (c,)],
                    kernel,
                    mode="nearest",
                )
    else:
        for i in range(data.shape[0]):
            out[i] = convolve(data[i], kernel, mode="nearest")
    return out


# ==============================
# Bilateral / Non-Local Means
# ==============================

@register("denoising_bilateral", aliases=["bilateral"])
def denoising_bilateral(
    data: ArrayLike,
    *,
    sigma_color: float = 0.1,
    sigma_spatial: float = 2.0,
) -> ArrayLike:
    """
    Edge-preserving bilateral filter (2D/3D). Requires scikit-image.
    """
    if _skr is None:
        raise ImportError("denoising_bilateral requires scikit-image. Install `scikit-image`.")
    has_c = has_channel_axis(data)
    out = np.empty_like(data, dtype=np.float32)
    for i in range(data.shape[0]):
        if has_c:
            C = data.shape[-1]
            for c in range(C):
                out[(i,) + (slice(None),) * (data.ndim - 2) + (c,)] = _skr.denoise_bilateral(
                    data[(i,) + (slice(None),) * (data.ndim - 2) + (c,)],
                    sigma_color=sigma_color,
                    sigma_spatial=sigma_spatial,
                    channel_axis=None,
                )
        else:
            out[i] = _skr.denoise_bilateral(
                data[i], sigma_color=sigma_color, sigma_spatial=sigma_spatial, channel_axis=None
            )
    return out


@register("denoising_nlm", aliases=["nlm"])
def denoising_nlm(
    data: ArrayLike,
    *,
    patch_size: int = 5,
    patch_distance: int = 6,
    h: float = 0.1,
) -> ArrayLike:
    """
    Non-Local Means denoising (requires scikit-image).
    """
    if _skr is None:
        raise ImportError("denoising_nlm requires scikit-image. Install `scikit-image`.")
    has_c = has_channel_axis(data)
    out = np.empty_like(data, dtype=np.float32)
    for i in range(data.shape[0]):
        if has_c:
            C = data.shape[-1]
            for c in range(C):
                out[(i,) + (slice(None),) * (data.ndim - 2) + (c,)] = _skr.denoise_nl_means(
                    data[(i,) + (slice(None),) * (data.ndim - 2) + (c,)],
                    patch_size=patch_size,
                    patch_distance=patch_distance,
                    h=h,
                    fast_mode=True,
                    channel_axis=None,
                    preserve_range=True,
                )
        else:
            out[i] = _skr.denoise_nl_means(
                data[i],
                patch_size=patch_size,
                patch_distance=patch_distance,
                h=h,
                fast_mode=True,
                channel_axis=None,
                preserve_range=True,
            )
    return out


# ===========================
# Diffusion (Perona–Malik)
# ===========================

@register("diffusion_anisotropic", aliases=["perona_malik", "pm"])
def diffusion_anisotropic(
    data: ArrayLike,
    *,
    n_iter: int = 10,
    k: float = 10.0,
    gamma: float = 0.15,
    option: int = 1,
) -> ArrayLike:
    """
    Perona–Malik anisotropic diffusion over spatial dims.
    option=1: exp(-(g/k)^2), option=2: 1/(1+(g/k)^2). Stability: gamma <= 0.25
    """
    if not (0 < gamma <= 0.25):
        raise ValueError("gamma must be in (0, 0.25]")
    if option not in (1, 2):
        raise ValueError("option must be 1 or 2")

    dim = infer_sample_dim(data)
    has_c = has_channel_axis(data)

    def _diffuse(vol: np.ndarray) -> np.ndarray:
        vol = vol.astype(np.float32, copy=True)
        for _ in range(n_iter):
            if dim == 2:
                nablaN = np.zeros_like(vol); nablaN[:-1, :] = vol[1:, :] - vol[:-1, :]
                nablaS = np.zeros_like(vol); nablaS[1:, :] = vol[:-1, :] - vol[1:, :]
                nablaE = np.zeros_like(vol); nablaE[:, :-1] = vol[:, 1:] - vol[:, :-1]
                nablaW = np.zeros_like(vol); nablaW[:, 1:] = vol[:, :-1] - vol[:, 1:]
                grads = (nablaN, nablaS, nablaE, nablaW)
            else:
                nablaZp = np.zeros_like(vol); nablaZp[:-1, :, :] = vol[1:, :, :] - vol[:-1, :, :]
                nablaZn = np.zeros_like(vol); nablaZn[1:, :, :] = vol[:-1, :, :] - vol[1:, :, :]
                nablaYp = np.zeros_like(vol); nablaYp[:, :-1, :] = vol[:, 1:, :] - vol[:, :-1, :]
                nablaYn = np.zeros_like(vol); nablaYn[:, 1:, :] = vol[:, :-1, :] - vol[:, 1:, :]
                nablaXp = np.zeros_like(vol); nablaXp[:, :, :-1] = vol[:, :, 1:] - vol[:, :, :-1]
                nablaXn = np.zeros_like(vol); nablaXn[:, :, 1:] = vol[:, :, :-1] - vol[:, :, 1:]
                grads = (nablaZp, nablaZn, nablaYp, nablaYn, nablaXp, nablaXn)

            def c(g):
                if option == 1:
                    return np.exp(-(g / k) ** 2, dtype=np.float32)
                return 1.0 / (1.0 + (g / k) ** 2)

            update = np.zeros_like(vol)
            for g in grads:
                update += c(np.abs(g)) * g
            vol = vol + gamma * update
        return vol

    out = np.empty_like(data, dtype=np.float32)
    if has_c:
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                out[(i,) + (slice(None),) * (data.ndim - 2) + (c,)] = _diffuse(
                    data[(i,) + (slice(None),) * (data.ndim - 2) + (c,)]
                )
    else:
        for i in range(data.shape[0]):
            out[i] = _diffuse(data[i])
    return out


# =========================
# Thresholding (adaptive)
# =========================

@register("thresholding_adaptive_mean", aliases=["local_mean"])
def thresholding_adaptive_mean(
    data: ArrayLike,
    window_size: int = 15,
    *,
    offset: float = 0.0,
) -> ArrayLike:
    """
    Local mean threshold: mask = x > (mean(x_window) - offset)
    """
    if window_size <= 1 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3")

    def _mean_thr(x):
        return x > (uniform_filter(x, size=(window_size,) * x.ndim) - offset)

    out = np.empty_like(data, dtype=np.uint8)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _mean_thr(data[sl]).astype(np.uint8)
    else:
        for i in range(data.shape[0]):
            out[i] = _mean_thr(data[i]).astype(np.uint8)
    return out


@register("thresholding_adaptive_gaussian", aliases=["local_gaussian"])
def thresholding_adaptive_gaussian(
    data: ArrayLike,
    window_sigma: float = 3.0,
    *,
    offset: float = 0.0,
) -> ArrayLike:
    """
    Local gaussian-weighted mean threshold: mask = x > (gaussian_mean - offset)
    """
    def _gauss_thr(x):
        mean_g = gaussian_filter(x, sigma=(window_sigma,) * x.ndim)
        return x > (mean_g - offset)

    out = np.empty_like(data, dtype=np.uint8)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _gauss_thr(data[sl]).astype(np.uint8)
    else:
        for i in range(data.shape[0]):
            out[i] = _gauss_thr(data[i]).astype(np.uint8)
    return out


@register("thresholding_adaptive_sauvola", aliases=["local_sauvola"])
def thresholding_adaptive_sauvola(
    data: ArrayLike,
    window_size: int = 15,
    *,
    k: float = 0.2,
    R: float = 0.5,
) -> ArrayLike:
    """
    Sauvola threshold: T = m*(1 + k*(s/R - 1)); mask = x > T
    """
    if window_size <= 1 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3")

    def _sauvola(x):
        m = uniform_filter(x, size=(window_size,) * x.ndim)
        m2 = uniform_filter(x * x, size=(window_size,) * x.ndim)
        s = np.sqrt(np.maximum(m2 - m * m, 0.0))
        T = m * (1.0 + k * (s / R - 1.0))
        return (x > T)

    out = np.empty_like(data, dtype=np.uint8)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _sauvola(data[sl]).astype(np.uint8)
    else:
        for i in range(data.shape[0]):
            out[i] = _sauvola(data[i]).astype(np.uint8)
    return out


# =========================
# Thresholding (multi-level)
# =========================

@register("thresholding_multi_level", aliases=["multilevel", "multi_otsu_fallback"])
def thresholding_multi_level(
    data: ArrayLike,
    n_classes: int = 3,
    *,
    per_sample: bool = True,
    normalize_per_sample: bool = True,
) -> ArrayLike:
    """
    Multi-class thresholding producing labels in {0..K-1}.
    Dependency-free fallback via 1D k-means on intensities.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")

    def _normalize(x):
        xmin, xmax = np.min(x), np.max(x)
        if xmax == xmin:
            return np.zeros_like(x, dtype=np.float32)
        return (x - xmin) / (xmax - xmin)

    def _kmeans_1d(x, K, iters=25):
        cents = np.percentile(x, np.linspace(0, 100, K, endpoint=False)[1:].tolist() + [100]).astype(np.float32)
        for _ in range(iters):
            idx = np.argmin(np.abs(x[:, None] - cents[None, :]), axis=1)
            for k in range(K):
                group = x[idx == k]
                if group.size > 0:
                    cents[k] = group.mean()
        sc = np.sort(cents)
        thr = (sc[:-1] + sc[1:]) / 2.0
        return thr

    def _apply_thresholds(x, thr):
        return np.digitize(x, thr, right=False)

    N = data.shape[0]
    out = np.empty_like(data, dtype=np.int16)

    if per_sample:
        for i in range(N):
            x = data[i].astype(np.float32)
            if normalize_per_sample:
                x = _normalize(x)
            thr = _kmeans_1d(x.ravel(), n_classes)
            out[i] = _apply_thresholds(x, thr)
        return out

    x = data.astype(np.float32)
    if normalize_per_sample:
        xs = [ _normalize(x[i]).ravel() for i in range(N) ]
        xf = np.concatenate(xs, axis=0)
    else:
        xf = x.ravel()
    thr = _kmeans_1d(xf, n_classes)
    for i in range(N):
        xi = x[i]
        if normalize_per_sample:
            xi = _normalize(xi)
        out[i] = _apply_thresholds(xi, thr)
    return out


# =========================
# Thresholding (hysteresis)
# =========================

@register("thresholding_hysteresis", aliases=["hysteresis"])
def thresholding_hysteresis(
    data: ArrayLike,
    low: float,
    high: float,
    *,
    connectivity: int = 1,
    normalize_per_sample: bool = False,
) -> ArrayLike:
    """
    True hysteresis using connectivity:
      Strong=x>=high; Weak=x>=low; keep weak pixels connected to any strong pixel.
    """
    if not (low < high):
        raise ValueError("Require low < high")

    def _normalize(x: ArrayLike) -> ArrayLike:
        xmin, xmax = np.min(x), np.max(x)
        if xmax == xmin:
            return np.zeros_like(x, dtype=np.float32)
        return (x - xmin) / (xmax - xmin)

    dim = infer_sample_dim(data)
    structure = np.ones((3,) * dim, dtype=bool) if connectivity == 1 else None

    def _hyst(x):
        if normalize_per_sample:
            x = _normalize(x)
        strong = x >= high
        weak = x >= low
        connected = binary_propagation(strong, mask=weak, structure=structure)
        return connected.astype(np.uint8)

    out = np.empty_like(data, dtype=np.uint8)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _hyst(data[sl])
    else:
        for i in range(data.shape[0]):
            out[i] = _hyst(data[i])
    return out


# =========================
# Morphology + EDT
# =========================

def _make_selem(dim: int, radius: int, shape: str = "ball") -> np.ndarray:
    """Create a binary structuring element for 2D/3D; shape in {'ball'/'disk','cube'/'square'}."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    shape = shape.lower()
    if _ball is not None and _disk is not None and _cube is not None and _square is not None:
        if dim == 2:
            return (_disk(radius) if shape in ("ball", "disk") else _square(2 * radius + 1)).astype(bool)
        else:
            return (_ball(radius) if shape in ("ball", "disk") else _cube(2 * radius + 1)).astype(bool)
    # Fallbacks
    if dim == 2:
        if shape in ("ball", "disk"):
            r = radius
            y, x = np.ogrid[-r:r + 1, -r:r + 1]
            return (x * x + y * y <= r * r)
        else:
            s = 2 * radius + 1
            return np.ones((s, s), dtype=bool)
    else:
        if shape in ("ball", "disk"):
            r = radius
            z, y, x = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
            return (x * x + y * y + z * z <= r * r)
        else:
            s = 2 * radius + 1
            return np.ones((s, s, s), dtype=bool)


@register("morphology_opening", aliases=["opening"])
def morphology_opening(
    data: ArrayLike,
    radius: int = 1,
    *,
    selem: Optional[np.ndarray] = None,
    shape: str = "ball",
) -> ArrayLike:
    """Binary opening on masks (per sample/channel)."""
    dim = infer_sample_dim(data)
    footprint = selem if selem is not None else _make_selem(dim, radius, shape)
    out = np.empty_like(data, dtype=data.dtype)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _binary_opening(data[sl].astype(bool), structure=footprint).astype(data.dtype)
    else:
        for i in range(data.shape[0]):
            out[i] = _binary_opening(data[i].astype(bool), structure=footprint).astype(data.dtype)
    return out


@register("morphology_closing", aliases=["closing"])
def morphology_closing(
    data: ArrayLike,
    radius: int = 1,
    *,
    selem: Optional[np.ndarray] = None,
    shape: str = "ball",
) -> ArrayLike:
    """Binary closing on masks (per sample/channel)."""
    dim = infer_sample_dim(data)
    footprint = selem if selem is not None else _make_selem(dim, radius, shape)
    out = np.empty_like(data, dtype=data.dtype)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _binary_closing(data[sl].astype(bool), structure=footprint).astype(data.dtype)
    else:
        for i in range(data.shape[0]):
            out[i] = _binary_closing(data[i].astype(bool), structure=footprint).astype(data.dtype)
    return out


@register("morphology_fill_holes", aliases=["fill_holes"])
def morphology_fill_holes(
    data: ArrayLike,
    *,
    connectivity: int = 1,
) -> ArrayLike:
    """Fill holes in binary masks (2D/3D), per sample/channel."""
    dim = infer_sample_dim(data)
    structure = np.ones((3,) * dim, dtype=bool) if connectivity == 1 else None
    out = np.empty_like(data, dtype=data.dtype)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _binary_fill_holes(data[sl].astype(bool), structure=structure).astype(data.dtype)
    else:
        for i in range(data.shape[0]):
            out[i] = _binary_fill_holes(data[i].astype(bool), structure=structure).astype(data.dtype)
    return out


@register("morphology_distance_transform", aliases=["distance_transform", "edt"])
def morphology_distance_transform(
    data: ArrayLike,
    *,
    invert: bool = False,
) -> ArrayLike:
    """
    Euclidean Distance Transform on binary images (2D/3D), per sample/channel.
    If invert=True, distance to foreground by inverting the mask first.
    Returns float32 distances.
    """
    def _edt(x):
        mask = ~x if invert else x
        return distance_transform_edt(mask).astype(np.float32)

    out = np.empty_like(data, dtype=np.float32)
    if has_channel_axis(data):
        C = data.shape[-1]
        for i in range(data.shape[0]):
            for c in range(C):
                sl = (i,) + (slice(None),) * (data.ndim - 2) + (c,)
                out[sl] = _edt(data[sl].astype(bool))
    else:
        for i in range(data.shape[0]):
            out[i] = _edt(data[i].astype(bool))
    return out


# ===============================
# (Optional) classic thresholds
# ===============================
# If you also want the earlier simple/global thresholds to be callable via the registry,
# here are standardized entries. They expect raw intensities (you can pre-normalize).

@register("thresholding_binary", aliases=["binary"])
def thresholding_binary(
    data: ArrayLike,
    threshold: float,
    *,
    normalize_per_sample: bool = True,
    dtype: Optional[np.dtype] = np.uint8,
) -> ArrayLike:
    """Simple binary threshold: x > threshold (optionally after per-sample min-max)."""
    def _normalize(x: ArrayLike) -> ArrayLike:
        xmin, xmax = np.min(x), np.max(x)
        if xmax == xmin:
            return np.zeros_like(x, dtype=np.float32)
        return (x - xmin) / (xmax - xmin)

    N = data.shape[0]
    out = np.empty_like(data, dtype=dtype)
    for i in range(N):
        img = data[i]
        if normalize_per_sample:
            img = _normalize(img)
        out[i] = (img > threshold).astype(dtype)
    return out


@register("thresholding_range", aliases=["range"])
def thresholding_range(
    data: ArrayLike,
    low: float,
    high: float,
    *,
    normalize_per_sample: bool = True,
    invert: bool = False,
    dtype: Optional[np.dtype] = np.uint8,
) -> ArrayLike:
    """Range threshold: keep low<=x<=high; invert=True to keep outside."""
    if low > high:
        raise ValueError(f"low ({low}) must be <= high ({high})")

    def _normalize(x: ArrayLike) -> ArrayLike:
        xmin, xmax = np.min(x), np.max(x)
        if xmax == xmin:
            return np.zeros_like(x, dtype=np.float32)
        return (x - xmin) / (xmax - xmin)

    N = data.shape[0]
    out = np.empty_like(data, dtype=dtype)
    for i in range(N):
        img = data[i]
        if normalize_per_sample:
            img = _normalize(img)
        mask = (img >= low) & (img <= high)
        out[i] = (np.logical_not(mask) if invert else mask).astype(dtype)
    return out
