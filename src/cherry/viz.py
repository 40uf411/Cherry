# viz.py — with registry

from __future__ import annotations
from typing import Dict, Optional, Sequence, Tuple, Union, List, Callable, Any
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# =========================
# Registry
# =========================
PLOT_REGISTRY: Dict[str, Callable[..., Any]] = {}

def register_plot(name: str, *, aliases: Optional[Sequence[str]] = None):
    """Decorator to register plotting functions under a canonical name + aliases (case-insensitive)."""
    def _wrap(fn: Callable[..., Any]):
        PLOT_REGISTRY[name.lower()] = fn
        if aliases:
            for a in aliases:
                PLOT_REGISTRY[str(a).lower()] = fn
        return fn
    return _wrap

def available_plots(prefix: Optional[str] = None) -> List[str]:
    keys = sorted(set(PLOT_REGISTRY.keys()))
    if prefix:
        prefix = prefix.lower()
        keys = [k for k in keys if k.startswith(prefix)]
    return keys

def draw(plot_name: str, /, *args, **kwargs) -> Any:
    """Call a registered plot by name."""
    fn = PLOT_REGISTRY.get(plot_name.lower())
    if fn is None:
        raise KeyError(f"Unknown plot '{plot_name}'. Try: {', '.join(available_plots())}")
    return fn(*args, **kwargs)

# =========================
# Small utilities
# =========================
def _infer_dim(arr: np.ndarray) -> int:
    if arr.ndim in (3, 4):  # (N,H,W[,C])
        return 2
    if arr.ndim in (4, 5):  # (N,D,H,W[,C])
        return 3
    raise ValueError(f"Unsupported array rank {arr.ndim} for dataset.")

def _has_channel(arr: np.ndarray) -> bool:
    return arr.ndim in (4, 5) and (arr.ndim % 2 == 0)

def _finalize_figure(fig: plt.Figure,
                     save_path: Optional[str],
                     caption: Optional[str],
                     return_fig: bool,
                     dpi: int = 300):
    if caption:
        fig.suptitle(caption, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if caption else None)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if return_fig:
        return fig
    plt.close(fig)
    return None

# Nice academic palette (Tableau-like, colorblind-friendly)
_DEFAULT_COLORS = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC949", "#AF7AA1", "#FF9DA7", "#9C755F", "#BAB0AC"
]

# =========================
# Multi-phase helper
# =========================
def _merge_phases_to_labels(img: np.ndarray, *, phase_axis: Optional[int]) -> np.ndarray:
    if phase_axis is None:
        if img.dtype == bool:
            return img.astype(np.uint8)
        uniq = np.unique(img)
        lut = {v: i for i, v in enumerate(uniq)}
        return np.vectorize(lut.get, otypes=[np.int16])(img).astype(np.int16)
    pa = phase_axis if phase_axis >= 0 else img.ndim + phase_axis
    img_ph_last = np.moveaxis(img, pa, -1)
    labels = np.zeros(img_ph_last.shape[:-1], dtype=np.int32)
    for k in range(img_ph_last.shape[-1]):
        labels[img_ph_last[..., k].astype(bool)] = k + 1
    return labels

# =========================
# Grid
# =========================
@register_plot("plot_grid", aliases=["grid"])
def plot_image_grid(
    data: np.ndarray,
    *,
    n: int = 5,
    sample_id: Optional[int] = None,
    direction: str = "D",            # 'H'|'W'|'D'
    spacing: Optional[int] = None,   # None => auto even spacing
    flatten: bool = False,           # flatten 3D along direction then sample random slices
    phase_axis: Optional[int] = None,# multiphase axis if present
    cmap: Optional[str] = "gray",
    save_path: Optional[str] = None,
    caption: Optional[str] = None,
    return_fig: bool = False,
    random_seed: Optional[int] = None,
) -> Optional[plt.Figure]:
    rng = np.random.default_rng(random_seed)
    dim = _infer_dim(data)
    total = n * n

    def _prep_img(img):
        if phase_axis is not None:
            return _merge_phases_to_labels(img, phase_axis=phase_axis)
        if img.ndim >= 3 and img.shape[-1] == 1:
            img = img[..., 0]
        return img

    if dim == 2:
        N = data.shape[0]
        idx = rng.choice(N, size=total, replace=False) if N >= total else rng.integers(0, N, size=total)
        imgs = []
        for i in idx:
            img = data[i]
            if phase_axis is not None:
                img = _merge_phases_to_labels(img, phase_axis=phase_axis)
            else:
                if img.ndim == 3 and _has_channel(data):
                    img = img[..., 0] if img.shape[-1] == 1 else np.mean(img, axis=-1)
            imgs.append(img)
    else:
        axis_map = {"D": 1, "H": 2, "W": 3}
        ax = axis_map.get(direction.upper(), 1)

        def _get_slices(vol) -> List[np.ndarray]:
            size = vol.shape[ax]
            if spacing is None:
                positions = np.linspace(0, size - 1, num=total, dtype=int)
            else:
                positions = np.arange(0, size, spacing, dtype=int)[:total]
                if positions.size < total:
                    pad = total - positions.size
                    extra = np.linspace(0, size - 1, num=pad, dtype=int)
                    positions = np.unique(np.concatenate([positions, extra]))[:total]
            slices = []
            for p in positions:
                if ax == 1:   # D
                    sl = vol[p, ...]
                elif ax == 2: # H
                    sl = vol[:, p, ...]
                else:         # W
                    sl = vol[:, :, p, ...]
                slices.append(_prep_img(sl))
            return slices

        if sample_id is not None:
            vol = data[sample_id]
            imgs = _get_slices(vol)
        elif flatten:
            all_slices = []
            for i in range(data.shape[0]):
                vol = data[i]
                size = vol.shape[ax]
                for p in range(size):
                    if ax == 1: sl = vol[p, ...]
                    elif ax == 2: sl = vol[:, p, ...]
                    else: sl = vol[:, :, p, ...]
                    all_slices.append(_prep_img(sl))
            K = len(all_slices)
            pick = rng.choice(K, size=total, replace=False) if K >= total else rng.integers(0, K, size=total)
            imgs = [all_slices[i] for i in pick]
        else:
            sid = int(rng.integers(0, data.shape[0]))
            vol = data[sid]
            imgs = _get_slices(vol)

    fig, axes = plt.subplots(n, n, figsize=(3*n, 3*n))
    axes = np.atleast_2d(axes)
    for k, axp in enumerate(axes.ravel()):
        if k < len(imgs):
            im = imgs[k]
            if im.dtype.kind in "iu":
                labels = np.unique(im)
                L = int(labels.max()) if labels.size else 1
                base = np.array([
                    [0.0, 0.0, 0.0],
                    [0.121, 0.466, 0.705],
                    [1.000, 0.498, 0.0549],
                    [0.172, 0.627, 0.172],
                    [0.839, 0.153, 0.157],
                    [0.580, 0.404, 0.741],
                    [0.549, 0.337, 0.294],
                    [0.890, 0.466, 0.760],
                    [0.498, 0.498, 0.498],
                    [0.737, 0.741, 0.133],
                ])
                repeats = max(1, (L + 1) // (base.shape[0]-1) + 1)
                cols = np.vstack([base[0:1], np.tile(base[1:], (repeats, 1))])[:L+1]
                cmap_lbl = ListedColormap(cols)
                axp.imshow(im, cmap=cmap_lbl, interpolation="nearest")
            else:
                axp.imshow(im, cmap=cmap or "gray", interpolation="nearest")
            axp.axis("off")
        else:
            axp.axis("off")
    return _finalize_figure(fig, save_path, caption, return_fig)

# =========================
# Line / Bar / Scatter
# =========================
def _coerce_series(
    data: Union[np.ndarray, Dict[str, np.ndarray]]
) -> Tuple[List[str], List[np.ndarray]]:
    if isinstance(data, dict):
        names = list(data.keys())
        series = []
        for k in names:
            arr = np.asarray(data[k])
            if arr.ndim != 2 or arr.shape[0] != 2:
                raise ValueError(f"Series '{k}' must have shape (2,M): first row Y, second row X.")
            series.append(arr)
        return names, series
    else:
        arr = np.asarray(data)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError("Matrix must have shape (2,M): first row Y, second row X.")
        return ["data"], [arr]

def _resolve_colors(names: List[str], colors: Optional[Dict[str, str]]) -> List[str]:
    if colors:
        return [colors.get(n, _DEFAULT_COLORS[i % len(_DEFAULT_COLORS)]) for i, n in enumerate(names)]
    return [_DEFAULT_COLORS[i % len(_DEFAULT_COLORS)] for i in range(len(names))]

@register_plot("plot_line", aliases=["line"])
def plot_line(
    data: Union[np.ndarray, Dict[str, np.ndarray]],
    *,
    x_label: str = "x",
    y_label: str = "y",
    colors: Optional[Dict[str, str]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    caption: Optional[str] = None,
    return_fig: bool = False,
) -> Optional[plt.Figure]:
    names, series = _coerce_series(data)
    cols = _resolve_colors(names, colors)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, arr, c in zip(names, series, cols):
        y, x = arr[0], arr[1]
        ax.plot(x, y, label=name, linewidth=2.0, color=c)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if len(names) > 1:
        ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    return _finalize_figure(fig, save_path, caption, return_fig)

@register_plot("plot_bar", aliases=["bar"])
def plot_bar(
    data: Union[np.ndarray, Dict[str, np.ndarray]],
    *,
    x_label: str = "x",
    y_label: str = "y",
    colors: Optional[Dict[str, str]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    caption: Optional[str] = None,
    return_fig: bool = False,
    mode: str = "group",           # "group" | "stack" | "separate"
    bar_alpha: float = 0.85,
) -> Optional[plt.Figure]:
    names, series = _coerce_series(data)
    cols = _resolve_colors(names, colors)
    fig, ax = plt.subplots(figsize=(6, 4))

    if not isinstance(data, dict) or mode == "separate":
        # keep the old simple behavior
        if isinstance(data, dict):
            start = 0
            for name, s, c in zip(names, series, cols):
                y, x = s[0], s[1]
                xs = np.arange(start, start + len(y))
                ax.bar(xs, y, color=c, alpha=bar_alpha, label=name)
                start += len(y)
            ax.set_xticks(np.arange(start))
            ax.set_xticklabels(np.concatenate([s[1] for s in series]).astype(str), rotation=45, ha="right")
        else:
            y, x = series[0]
            ax.bar(x, y, color=cols[0], alpha=bar_alpha)
            ax.set_xticks(x); ax.set_xticklabels(x.astype(str), rotation=45, ha="right")
    else:
        # --- NEW: align by shared categories ---
        # 1) union of categories (keeps numeric order; falls back to string sort)
        x_all = np.concatenate([s[1] for s in series])
        try:
            cats = np.unique(x_all.astype(float))  # numeric categories
            cat_labels = cats.astype(str)
        except Exception:
            cats = np.unique(x_all.astype(str))    # string categories
            cat_labels = cats

        n_cat = len(cats); n_ser = len(series)
        # 2) build Y matrix (n_ser x n_cat), NaN where missing
        Y = np.full((n_ser, n_cat), np.nan, dtype=float)
        for i, s in enumerate(series):
            y, x = s[0].astype(float), s[1]
            # map indices in cats
            try:
                idx = np.searchsorted(cats, x.astype(float))
            except Exception:
                # string categories
                x_str = x.astype(str)
                idx = np.array([np.where(cats == xi)[0][0] for xi in x_str])
            Y[i, idx] = y

        x_pos = np.arange(n_cat, dtype=float)

        if mode == "group":
            # skinny bars offset around each category center
            width = 0.8 / max(n_ser, 1)
            offsets = (np.arange(n_ser) - (n_ser - 1) / 2.0) * width
            for i, (name, c) in enumerate(zip(names, cols)):
                ax.bar(x_pos + offsets[i], np.nan_to_num(Y[i]), width=width, color=c, alpha=bar_alpha, label=name)
        elif mode == "stack":
            width = 0.8
            base = np.zeros(n_cat, dtype=float)
            for name, row, c in zip(names, Y, cols):
                vals = np.nan_to_num(row)
                ax.bar(x_pos, vals, bottom=base, width=width, color=c, alpha=bar_alpha, label=name)
                base += vals
        else:
            raise ValueError("mode must be 'group', 'stack', or 'separate'.")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(cat_labels, rotation=45, ha="right")

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if len(names) > 1:
        ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    return _finalize_figure(fig, save_path, caption, return_fig)


@register_plot("plot_scatter", aliases=["scatter"])
def plot_scatter(
    data: Union[np.ndarray, Dict[str, np.ndarray]],
    *,
    x_label: str = "x",
    y_label: str = "y",
    colors: Optional[Dict[str, str]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    caption: Optional[str] = None,
    return_fig: bool = False,
    s: float = 16.0,
    alpha: float = 0.9,
) -> Optional[plt.Figure]:
    names, series = _coerce_series(data)
    cols = _resolve_colors(names, colors)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, arr, c in zip(names, series, cols):
        y, x = arr[0], arr[1]
        ax.scatter(x, y, s=s, alpha=alpha, label=name, color=c)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if len(names) > 1:
        ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    return _finalize_figure(fig, save_path, caption, return_fig)

# =========================
# Triangle (ternary)
# =========================
@register_plot("plot_triangle", aliases=["triangle", "ternary"])
def plot_triangle(
    data: Union[Dict[str, float], Dict[str, np.ndarray], Dict[str, Sequence[Sequence[float]]]],
    *,
    component_names: Optional[Tuple[str, str, str]] = None,   # axis labels (A,B,C). If None and single-point dict with 3 keys -> use those keys.
    normalize: bool = True,                                   # normalize each point to sum=1
    colors: Optional[Dict[str, str]] = None,                  # dataset name -> color
    show_point_labels: bool = False,                          # draw small labels near dots
    point_size: float = 36.0,
    alpha: float = 0.9,
    n_grid: int = 9,
    save_path: Optional[str] = None,
    caption: Optional[str] = None,
    return_fig: bool = False,
) -> Optional[plt.Figure]:
    """
    Ternary plot that accepts:
      1) Single point: dict of exactly 3 floats (component -> value)
      2) Multiple datasets: dict[name] -> array-like of shape (M,3) with rows [A,B,C] per point

    Values can be proportions (sum≈1) or percentages (sum≈100). If `normalize=True`, each point is
    normalized to sum=1 automatically.

    Example (multi):
        data = {
            "Set A": np.array([[40,35,25],[30,50,20]]),  # percentages
            "Set B": [[0.2,0.6,0.2],[0.1,0.7,0.2]],      # fractions
        }
        plot_triangle(data, component_names=("Phase A","Phase B","Phase C"),
                      colors={"Set A":"#4E79A7","Set B":"#E15759"})
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # ---------- helpers ----------
    def _to_array_points(obj) -> np.ndarray:
        arr = np.asarray(obj, dtype=float)
        if arr.ndim == 1:
            if arr.size != 3:
                raise ValueError("Each point must have exactly 3 components.")
            arr = arr.reshape(1, 3)
        if arr.shape[1] != 3:
            raise ValueError("Points must be of shape (M, 3).")
        return arr

    def _normalize_rows(P: np.ndarray) -> np.ndarray:
        s = P.sum(axis=1, keepdims=True)
        # handle 100%-scale or already 1.0
        s = np.where(np.isclose(s, 100.0), 100.0, s)
        s = np.where(np.isclose(s, 1.0), 1.0, s)
        if normalize:
            s = np.where(s == 0.0, 1.0, s)
            return P / s
        # else: accept sums of 1 or 100 only
        bad = ~np.isclose(s, 1.0) & ~np.isclose(s, 100.0)
        if np.any(bad):
            raise ValueError("Each point must sum to 1.0 or 100.0, or set normalize=True.")
        return P / np.where(np.isclose(s, 100.0), 100.0, 1.0)

    # ---------- coerce inputs ----------
    multi_mode = True
    dataset_points: Dict[str, np.ndarray] = {}

    if isinstance(data, dict) and len(data) == 3 and all(isinstance(v, (int, float, np.floating)) for v in data.values()):
        # single dataset, single point specified as {comp: value}
        comps = list(data.keys())
        if component_names is None:
            component_names = (str(comps[0]), str(comps[1]), str(comps[2]))
        P = np.array([[data[comps[0]], data[comps[1]], data[comps[2]]]], dtype=float)
        dataset_points = {"data": _normalize_rows(P)}
        multi_mode = False
    else:
        # dict[name] -> (M,3)
        for name, pts in data.items():  # type: ignore[union-attr]
            arr = _to_array_points(pts)
            dataset_points[str(name)] = _normalize_rows(arr)
        if component_names is None:
            component_names = ("A", "B", "C")

    assert component_names is not None

    # ---------- geometry ----------
    A = np.array([0.0, 0.0])
    B = np.array([1.0, 0.0])
    C = np.array([0.5, np.sqrt(3)/2])

    def to_xy(a: float, b: float, c: float) -> np.ndarray:
        return a*A + b*B + c*C

    # ---------- draw ----------
    fig, ax = plt.subplots(figsize=(6, 5.6))

    # triangle border
    ax.plot([A[0], B[0]], [A[1], B[1]], color="black", lw=1)
    ax.plot([B[0], C[0]], [B[1], C[1]], color="black", lw=1)
    ax.plot([C[0], A[0]], [C[1], A[1]], color="black", lw=1)

    # grid (three families: constant a, b, c)
    grid_col = "#d0d0d0"; grid_col2 = "#e8e8e8"
    levels = np.linspace(1/(n_grid+1), n_grid/(n_grid+1), n_grid)
    for t in levels:
        p1, p2 = to_xy(t, 1-t, 0), to_xy(t, 0, 1-t)    # a=t (|| BC)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=grid_col, lw=0.6)
        p1, p2 = to_xy(1-t, t, 0), to_xy(0, t, 1-t)    # b=t (|| AC)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=grid_col, lw=0.6)
        p1, p2 = to_xy(1-t, 0, t), to_xy(0, 1-t, t)    # c=t (|| AB)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=grid_col2, lw=0.6)

    # palette
    default_cols = [
        "#4E79A7", "#E15759", "#59A14F", "#F28E2B", "#76B7B2",
        "#EDC949", "#AF7AA1", "#FF9DA7", "#9C755F", "#BAB0AC"
    ]
    def _color_for(i, name):
        if colors and name in colors:
            return colors[name]
        return default_cols[i % len(default_cols)]

    # plot datasets
    for i, (name, P) in enumerate(dataset_points.items()):
        xy = np.vstack([to_xy(a, b, c) for a, b, c in P])
        ax.scatter(xy[:,0], xy[:,1], s=point_size, alpha=alpha, color=_color_for(i, name), label=name, edgecolor="none", zorder=3)
        if show_point_labels:
            for j, (x, y) in enumerate(xy):
                ax.text(x+0.01, y, f"{name}[{j}]", fontsize=8, color=_color_for(i, name))

    # vertex labels
    ax.text(A[0]-0.04, A[1]-0.04, component_names[0], ha="right", va="top")
    ax.text(B[0]+0.04, B[1]-0.04, component_names[1], ha="left", va="top")
    ax.text(C[0], C[1]+0.04, component_names[2], ha="center", va="bottom")

    if len(dataset_points) > 1:
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.12, 1.02))

    ax.set_aspect("equal"); ax.set_axis_off()
    return _finalize_figure(fig, save_path, caption, return_fig)

if __name__ == "__main__":
    import os
    import numpy as np
    from viz import draw

    outdir = "./tmp"
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(0)

    # ---------- Synthetic datasets ----------
    N2, H, W = 40, 64, 64
    data2d = (rng.random((N2, H, W)) > 0.6).astype(np.uint8)

    P = 3
    phases2d = np.zeros((N2, P, H, W), dtype=np.uint8)
    for i in range(P):
        phases2d[:, i] = (rng.random((N2, H, W)) > (0.6 + 0.1 * i)).astype(np.uint8)

    N3, D = 6, 48
    data3d = (rng.random((N3, D, H, W)) > 0.7).astype(np.uint8)

    phases3d = np.zeros((N3, D, H, W, P), dtype=np.uint8)
    for i in range(P):
        phases3d[..., i] = (rng.random((N3, D, H, W)) > (0.7 + 0.05 * i)).astype(np.uint8)

    # ---------- GRID PLOTS ----------
    draw("grid", data=data2d, n=5, save_path=f"{outdir}/grid_2d.png", caption="2D Grid")
    draw("grid", data=phases2d, n=5, phase_axis=1, save_path=f"{outdir}/grid_2d_multiphase.png",
         caption="2D Grid (Merged Phases)")
    draw("grid", data=data3d, n=4, sample_id=1, direction="D", save_path=f"{outdir}/grid_3d_sample_d.png",
         caption="3D Slices (sample_id=1, D)")
    draw("grid", data=data3d, flatten=True, direction="H", save_path=f"{outdir}/grid_3d_flatten_h.png",
         caption="3D Flattened Slices (H)")
    draw("grid", data=phases3d, n=4, sample_id=2, direction="W", phase_axis=-1,
         save_path=f"{outdir}/grid_3d_multiphase_w.png", caption="3D Multiphase (Merged, W)")

    # ---------- SERIES DATA ----------
    M = 50
    x = np.linspace(0, 10, M)
    y = np.sin(x) + 0.1 * rng.standard_normal(M)
    single_series = np.vstack([y, x])

    y2 = 0.5 * np.cos(x) + 0.1 * rng.standard_normal(M)
    y3 = 0.3 * np.sin(2 * x) + 0.1 * rng.standard_normal(M)
    series_dict = {
        "Dataset A": np.vstack([y, x]),
        "Dataset B": np.vstack([y2, x]),
        "Dataset C": np.vstack([y3, x]),
    }
    colors = {"Dataset A": "#4E79A7", "Dataset B": "#E15759", "Dataset C": "#59A14F"}

    # ---------- LINE/BAR/SCATTER ----------
    draw("line", data=single_series, x_label="r", y_label="S2(r)",
         ylim=(-1.5, 1.5), save_path=f"{outdir}/line_single.png", caption="Line (single)")
    draw("line", data=series_dict, x_label="r", y_label="S2(r)", colors=colors,
         ylim=(-1.5, 1.5), save_path=f"{outdir}/line_multi.png", caption="Line (multi)")

    xb = np.arange(5)
    db = {
        "Set 1": np.vstack([rng.normal(5, 1, xb.size), xb]),
        "Set 2": np.vstack([rng.normal(4, 1, xb.size), xb]),
    }
    draw("bar", data=db, x_label="Category", y_label="Value", mode="group",
         save_path=f"{outdir}/bar_multi.png", caption="Bar (multi)")
    draw("bar", data=np.vstack([rng.normal(6, 1, xb.size), xb]),
         x_label="Category", y_label="Value", save_path=f"{outdir}/bar_single.png", caption="Bar (single)")

    draw("scatter", data=single_series, x_label="x", y_label="y",
         save_path=f"{outdir}/scatter_single.png", caption="Scatter (single)")
    draw("scatter", data=series_dict, x_label="x", y_label="y", colors=colors,
         save_path=f"{outdir}/scatter_multi.png", caption="Scatter (multi)")

    # ---------- TRIANGLE ----------
    # Single dataset / single point
    draw("triangle", data={"Phase A": 40, "Phase B": 35, "Phase C": 25},
         save_path=f"{outdir}/triangle_single.png", caption="Triangle Single Point")

    # Single dataset / multiple points
    points_single = np.array([[40, 35, 25], [20, 50, 30], [33, 33, 34]])
    draw("triangle", data={"OnlySet": points_single}, component_names=("Phase A","Phase B","Phase C"),
         save_path=f"{outdir}/triangle_single_dataset_multi_points.png", caption="Triangle Multi Points (Single Dataset)",
         show_point_labels=True)

    # Multiple datasets / multiple points each
    points_multi = {
        "Set A": np.array([[40, 35, 25], [30, 40, 30]]),
        "Set B": np.array([[20, 50, 30], [25, 45, 30], [33, 33, 34]]),
    }
    triangle_colors = {"Set A": "#4E79A7", "Set B": "#E15759"}
    draw("triangle", data=points_multi, component_names=("Phase A","Phase B","Phase C"),
         colors=triangle_colors, save_path=f"{outdir}/triangle_multi_dataset.png",
         caption="Triangle Multi-Dataset", show_point_labels=False)

    print(f"Saved figures to {outdir}")



