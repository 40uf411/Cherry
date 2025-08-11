# Cherry — Microstructure Pipelines

Cherry is a lightweight, reproducible pipeline runner for microstructure **processing**, **analysis**, and **visualization**. It connects your registries (processing/analysis/viz) to a declarative **YAML DAG**, supports **parameter sweeps**, caches intermediate **artifacts** (NPZ/Zarr/PNG), and writes clean **provenance** with an HTML report.

---

## Highlights

* **DAG pipelines**: branch/merge graphs declared in YAML
* **Parameter sweeps**: per‑node grids or named sets
* **Caching**: content‑hash keys (function + params + input hashes)
* **Large arrays**: smart NPZ vs. Zarr selection (chunked, compressed)
* **Provenance**: manifest, timings, env snapshot, deterministic seeds
* **Report**: HTML summary (+ DAG image if Graphviz is available)
* **CLI**: `python -m cherry.cli run -c pipeline.yaml` (or `cherry-cli` if exposed)

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Python**: 3.9+

### Optional/extra dependencies

Cherry enables features when these are present:

* `zarr` (save big arrays as chunked Zarr)
* `tifffile` (load TIFF stacks)
* `graphviz` Python binding + Graphviz binaries (render `dag.png`)
* `porespy` (richer 3D metrics; Cherry falls back to skimage/NumPy when absent)
* `scikit-image` (extra denoising & morphology)

---

## Repository layout

```
pyproject.toml
readme.md
requirements.txt

.vscode/
  settings.json

cherry/
  __init__.py
  analysis.py      # reference analysis registry
  process.py       # reference processing registry
  viz.py           # reference plotting registry
  config.py        # pydantic models for YAML schema
  core.py          # engine: DAG exec, caching, artifacts, manifest, DAG render
  runner.py        # top-level run orchestration + HTML report
  cli.py           # Typer CLI
  load.py          # dataset loaders & shape normalization helpers
  report.py        # HTML run report

pipelines/
  example.yaml     # a sample pipeline config
```

> The registries under `cherry/` are **working references** you can use as‑is or copy into your own project. You can also point Cherry at your own modules named `processing`, `analysis`, and `viz` (see **How Cherry resolves functions**).

---

## Data shape conventions

Cherry assumes **channel‑last** data and enforces rank by dimensionality:

* **2D samples** → rank **3** `(N,H,W)` or **4** `(N,H,W,C)`
* **3D volumes** → rank **4** `(N,D,H,W)` or **5** `(N,D,H,W,C)`

If a file is missing only the leading sample axis, Cherry will auto‑expand it.

---

## Quickstart

1. Create a pipeline YAML (e.g., `pipelines/example.yaml`):

```yaml
pipeline:
  name: demo_microstructure
  random_state: 42
  cache: auto         # auto|off|force
  strict: true
  outputs_dir: runs

inputs:
  data_path: data/sample.npz

# Graph nodes (DAG)
graph:
  - id: 01_load
    kind: load
    fn: loader_npy_npz
    params: { path: ${inputs.data_path} }
    outputs: { array: raw }

  - id: 02_clip
    kind: process
    fn: intensity_percentile_clipping
    inputs: [raw]
    params: { pmin: 1, pmax: 99, rescale_to: [0, 1], mode: per_sample }
    outputs: { array: clipped }

  - id: 03_gaussian
    kind: process
    fn: filtering_gaussian
    inputs: [clipped]
    params: { sigma: 1.0, per_channel: true }
    outputs: { array: smooth }

  - id: 04_hist
    kind: analyze
    fn: histogram
    inputs: [smooth]
    params: { bins: 128, density: true, per_channel: false }
    outputs: { table: hist }

  - id: 05_plot_hist
    kind: visualize
    fn: plot_bar
    inputs: [hist]
    params:
      x_label: bin
      y_label: density
      save_path: figures/hist.png
    outputs: { figure: hist_fig }

# Optional: parameter sweeps (per‑node)
- id: 03_gaussian
  sweep:
    grid:
      sigma: [0.5, 1.0, 1.5]
```

2. Run it:

```bash
# preferred
python -m cherry.cli run --config pipelines/example.yaml

# if you expose an entry point (see packaging below)
cherry-cli run -c pipelines/example.yaml
```

3. Inspect outputs (timestamps are created per run):

```
runs/demo_microstructure/run-YYYYmmdd-HHMMSS/
  config.yaml
  manifest.json
  cache_index.json
  report.html
  dag.png                 # when Graphviz is available
  logs/run.log            # JSONL events
  artifacts/*.npz|.zarr   # arrays
  tables/*.npz            # dict-of-arrays tables
  figures/*.png           # saved figures from viz nodes
  json/*.json             # JSON artifacts
  sweep-000/ ...          # per‑sweep subruns when sweeps are active
```

---

## How Cherry resolves functions

Each graph node’s `fn` is looked up in this order:

1. **Built-ins** (loaders/exports):

   * `loader_npy_npz` (read `.npy`/`.npz`)
   * `loader_tiff` (if `tifffile` available)
   * `export_npz`, `export_zarr`
2. **Your registries** (importable modules):

   * `processing.METHOD_REGISTRY`
   * `analysis.METHOD_REGISTRY`
   * `viz.PLOT_REGISTRY`

> The reference registries in this repo live under `cherry/process.py`, `cherry/analysis.py`, and `cherry/viz.py`. You can use them directly (e.g., `fn: filtering_gaussian`, `fn: phase_fractions`, `fn: plot_line`) or create your own registries with the same pattern.

---

## YAML schema (overview)

```yaml
pipeline:             # global settings
  name: str
  random_state: int
  cache: auto|off|force
  strict: bool
  outputs_dir: str

inputs:               # free variables to reference as ${inputs.key}
  key: any

graph:                # list of nodes
  - id: str
    kind: load|process|analyze|visualize|export
    fn: str           # registry key
    inputs: [labels]
    params: { ... }   # validated per function
    requires:         # optional runtime checks
      spatial_dim: [2]|[3]|[2,3]
      binary: true|false
      labeled: true|false
      channel_last: true|false
    outputs:          # labels you will reference downstream
      array|figure|table|json|path: label
    cache: auto|off|force
    seed: int         # per‑node RNG override
    sweep:            # per‑node sweep (grid or named sets)
      grid:
        param_a: [v1, v2]
      # or:
      sets:
        - { name: small, params: { sigma: 0.5 } }
```

> A legacy top‑level `sweep:` is still accepted, but per‑node sweeps are preferred.

---

## Caching & artifacts

* **Cache keys** are SHA‑256 hashes of the **function signature**, **params**, and **input artifact hashes**. If a node’s key is unchanged, its result is reused.
* **Arrays** are saved as compressed **NPZ** by default. For large arrays (size‑based threshold), Cherry writes **Zarr** (chunked, compressed).
* **Tables** (dict of arrays) → NPZ; **Figures** → PNG (registered by your plotting code); **JSON** → `.json`.
* All artifacts are recorded into the run **manifest** with shape, dtype, and content hash for reproducibility.

---

## HTML report

Each run writes a compact `report.html` that includes:

* Pipeline settings and duration
* Environment snapshot (Cherry version, Python, platform, select packages)
* DAG image (`dag.png`) when Graphviz is available
* Node table (start/end, duration, cache hits)
* Collected **figures** and links to **tables**
* Links to `config.yaml`, `manifest.json`, and `logs/run.log`

---

## CLI

Cherry uses \[Typer] under the hood.

```
# Show version and help
python -m cherry.cli --version
python -m cherry.cli --help

# Run a pipeline
python -m cherry.cli run -c pipelines/example.yaml -o runs
```

If you package this project, expose an entry point named `cherry-cli`:

```toml
[project.scripts]
cherry-cli = "cherry.cli:main"
```

---

## Reference registries (what’s included)

### Processing (`cherry/process.py`)

Handy building blocks for intensity scaling, smoothing/filters, denoising, diffusion, and morphology. A (non‑exhaustive) sample:

* `intensity_windowing(window, rescale_to, clip)`
* `intensity_percentile_clipping(pmin, pmax, mode=global|per_sample|per_channel, rescale_to)`
* `filtering_gaussian(sigma, per_channel)`
* `filtering_mean(size, per_channel)`
* `filtering_custom_convolution(kernel, per_channel)`
* `denoising_bilateral(...)` (requires scikit‑image)
* `denoising_nlm(...)` (requires scikit‑image)
* `diffusion_anisotropic(n_iter, k, gamma, option)`
* Binary morphology and utilities (`binary_open/close/fill`, distance transforms, etc.)

> Registering your own functions is trivial:
>
> ```python
> from cherry.process import register
>
> @register("threshold_otsu", aliases=["otsu"])
> def threshold_otsu(x, *, per_channel=False):
>     ...
>     return labels
> ```

### Analysis (`cherry/analysis.py`)

* `phase_fractions(labels=..., per_channel=...)`
* `histogram(phase=None, bins=..., range=..., density=...)`
* **Minkowski functionals**: `minkowski_volume_fraction`, `minkowski_surface_area`, `minkowski_euler_characteristic`
* **Chord length**: `chord_length_distribution(axis=..., bins=..., L_avg=...)`
* **Lineal path**: `lineal_path_distribution(axis=..., bins=...)`
* (and more; extend via the same `@register` decorator)

### Visualization (`cherry/viz.py`)

* Image grids for 2D/3D (`plot_grid`), with optional multi‑phase label coloring
* Line/Bar plots (`plot_line`, `plot_bar`) that accept either a 2×M array `[y; x]` or a dict of named series

All registry lookups are **case‑insensitive**.

---

## Developing your own pipelines

1. **Author** a function in your registry and register it with `@register(...)` (processing/analysis) or `@register_plot(...)` (viz).
2. **Reference** it by name in YAML (`fn: your_method_name`).
3. **Validate** with `strict: true` to fail fast on dimension/phase/channel mismatches.
4. **Scale up** by adding per‑node `sweep:` sections or by switching cache to `force` for cold runs.

---

## Troubleshooting

* **Function not found**: ensure your module (`processing`, `analysis`, or `viz`) is importable on `PYTHONPATH`, or use the built‑in loaders/exports.
* **Shape errors**: double‑check that 2D/3D ranks follow the conventions and that channels are last.
* **Graphviz not found**: install the `graphviz` package **and** system binaries to render `dag.png`.
* **Huge arrays**: install `zarr` to enable chunked, compressed storage.

---

## License

MIT (or your preferred license; update this section if different).
