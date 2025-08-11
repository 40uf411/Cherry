from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Callable, Union
import os, io, json, hashlib, time, inspect, shutil, sys, platform, datetime
from dataclasses import dataclass, asdict
import numpy as np

# Optional deps
try:
    import zarr
    _HAS_ZARR = True
except Exception:
    _HAS_ZARR = False

try:
    import yaml
    _HAS_YAML = True
except Exception:
    _HAS_YAML = False

try:
    from graphviz import Digraph
    _HAS_GRAPHVIZ = True
except Exception:
    _HAS_GRAPHVIZ = False

try:
    import importlib.metadata as _ilm
except Exception:  # py<3.8
    import importlib_metadata as _ilm  # type: ignore

from .config import Config, Node, Pipeline, Requires, CachePolicy
from . import __version__ as CHERRY_VERSION

# ---------- registry bridge ----------
def _resolve_fn(name: str) -> Callable[..., Any]:
    """
    Search across processing/analysis/viz registries and built-in loaders/exporters.
    """
    # Built-ins
    if name in LOADER_REGISTRY:
        return LOADER_REGISTRY[name]
    if name in EXPORT_REGISTRY:
        return EXPORT_REGISTRY[name]

    # External registries (user modules)
    # processing
    try:
        from processing import METHOD_REGISTRY as _PROC  # type: ignore
        if name.lower() in _PROC:
            return _PROC[name.lower()]
    except Exception:
        pass
    # analysis
    try:
        from analysis import METHOD_REGISTRY as _AN  # type: ignore
        if name.lower() in _AN:
            return _AN[name.lower()]
    except Exception:
        pass
    # viz
    try:
        from viz import PLOT_REGISTRY as _VIZ  # type: ignore
        if name.lower() in _VIZ:
            return _VIZ[name.lower()]
    except Exception:
        pass
    raise KeyError(f"Function '{name}' not found in registries or built-ins.")

# ---------- helpers ----------
def _json_dumps_sorted(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))

def _sha256_bytes(b: bytes) -> str:
    h = hashlib.sha256(); h.update(b); return h.hexdigest()

def _sha256_obj(obj: Any) -> str:
    return _sha256_bytes(_json_dumps_sorted(obj).encode("utf-8"))

def _infer_dim(arr: np.ndarray) -> int:
    if arr.ndim in (3,4): return 2
    if arr.ndim in (4,5): return 3
    raise ValueError(f"Unsupported array rank {arr.ndim}")

def _is_binary(arr: np.ndarray) -> bool:
    if not np.issubdtype(arr.dtype, np.integer) and not np.issubdtype(arr.dtype, np.bool_):
        return False
    u = np.unique(arr)
    return u.size <= 2 and set(u.tolist()).issubset({0,1})

def _is_labeled(arr: np.ndarray) -> bool:
    return np.issubdtype(arr.dtype, np.integer) and np.unique(arr).size > 2

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def _now_iso() -> str:
    return datetime.datetime.utcnow().isoformat() + "Z"

# ---------- Structured JSON logger ----------
class JSONLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        _ensure_dir(log_path)
        # rotate if >10MB
        if os.path.exists(log_path) and os.path.getsize(log_path) > 10 * 1024 * 1024:
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.move(log_path, f"{log_path}.{ts}.bak")

    def log(self, event: str, **fields):
        rec = {"ts": _now_iso(), "event": event, **fields}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(_json_dumps_sorted(rec) + "\n")

# ---------- Artifact ----------
@dataclass
class Artifact:
    id: str
    type: str                         # array|figure|table|json|path
    path: Optional[str]
    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    spatial_dim: Optional[int] = None
    phases: Optional[int] = None
    channels: Optional[int] = None
    hash: Optional[str] = None
    meta: Dict[str, Any] = None

# ---------- Artifact store ----------
class ArtifactStore:
    def __init__(self, root: str, zarr_threshold_bytes: int = 1_000_000_000):
        self.root = root
        self.zarr_threshold_bytes = zarr_threshold_bytes
        os.makedirs(self.root, exist_ok=True)

    # save/load arrays
    def save_array(self, name: str, arr: np.ndarray) -> Artifact:
        arr = np.asarray(arr)
        a_hash = _sha256_obj({
            "shape": arr.shape, "dtype": str(arr.dtype),
            "data_hash": _sha256_bytes(arr.tobytes())
        })
        # choose backend
        est_bytes = arr.size * arr.dtype.itemsize
        if _HAS_ZARR and est_bytes >= self.zarr_threshold_bytes:
            path = os.path.join(self.root, "artifacts", f"{name}-{a_hash}.zarr")
            _ensure_dir(path + "/dummy")
            z = zarr.open(path, mode="w", shape=arr.shape, dtype=arr.dtype, chunks=True)
            z[:] = arr
            a_path = path
        else:
            path = os.path.join(self.root, "artifacts", f"{name}-{a_hash}.npz")
            _ensure_dir(path)
            np.savez_compressed(path, arr=arr)
            a_path = path
        return Artifact(
            id=name, type="array", path=a_path, shape=arr.shape, dtype=str(arr.dtype),
            spatial_dim=_infer_dim(arr) if arr.ndim in (3,4,5) else None,
            hash=a_hash, meta={}
        )

    def save_table(self, name: str, table: Dict[str, np.ndarray]) -> Artifact:
        # Save dict of arrays as .npz
        for k,v in table.items():
            table[k] = np.asarray(v)
        data_hash = _sha256_obj({k: _sha256_bytes(np.asarray(v).tobytes()) for k,v in table.items()})
        path = os.path.join(self.root, "tables", f"{name}-{data_hash}.npz")
        _ensure_dir(path)
        np.savez_compressed(path, **table)
        return Artifact(id=name, type="table", path=path, hash=data_hash, meta={"keys": list(table.keys())})

    def save_json(self, name: str, obj: Any) -> Artifact:
        s = _json_dumps_sorted(obj)
        h = _sha256_bytes(s.encode("utf-8"))
        path = os.path.join(self.root, "json", f"{name}-{h}.json")
        _ensure_dir(path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(s)
        return Artifact(id=name, type="json", path=path, hash=h)

    def register_figure(self, name: str, path: str) -> Artifact:
        # assume plot already saved by viz function
        h = None
        try:
            with open(path, "rb") as f:
                h = _sha256_bytes(f.read())
        except Exception:
            pass
        return Artifact(id=name, type="figure", path=path, hash=h)

# ---------- cache index ----------
class CacheIndex:
    def __init__(self, path: str):
        self.path = path
        self._idx: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._idx = json.load(f)
            except Exception:
                self._idx = {}

    def save(self):
        _ensure_dir(self.path)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._idx, f, indent=2)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._idx.get(key)

    def set(self, key: str, value: Dict[str, Any]):
        self._idx[key] = value

# ---------- built-in loaders & exporters ----------
LOADER_REGISTRY: Dict[str, Callable[..., Any]] = {}
EXPORT_REGISTRY: Dict[str, Callable[..., Any]] = {}

def register_loader(name: str):
    def _wrap(fn):
        LOADER_REGISTRY[name] = fn; return fn
    return _wrap

def register_export(name: str):
    def _wrap(fn):
        EXPORT_REGISTRY[name] = fn; return fn
    return _wrap

@register_loader("loader_npy_npz")
def _loader_npy_npz(path: str) -> np.ndarray:
    p = str(path)
    if p.endswith(".npy"):
        return np.load(p)
    if p.endswith(".npz"):
        d = np.load(p)
        for k in ("arr", "arr_0"):
            if k in d: return d[k]
        k0 = list(d.keys())[0]
        return d[k0]
    raise ValueError("loader_npy_npz expects a .npy or .npz path")

try:
    import tifffile as _tif
    @register_loader("loader_tiff")
    def _loader_tiff(path: str) -> np.ndarray:
        arr = _tif.imread(str(path))
        return np.asarray(arr)
except Exception:
    pass

@register_export("export_npz")
def _export_npz(path: str, data: Union[np.ndarray, Dict[str, np.ndarray]]) -> str:
    p = str(path)
    _ensure_dir(p)
    if isinstance(data, dict):
        np.savez_compressed(p, **{k: np.asarray(v) for k,v in data.items()})
    else:
        np.savez_compressed(p, arr=np.asarray(data))
    return p

@register_export("export_zarr")
def _export_zarr(path: str, data: np.ndarray) -> str:
    if not _HAS_ZARR:
        raise ImportError("zarr not installed")
    _ensure_dir(path + "/dummy")
    z = zarr.open(str(path), mode="w", shape=data.shape, dtype=data.dtype, chunks=True)
    z[:] = data
    return str(path)

# ---------- manifest ----------
class Manifest:
    def __init__(self, root: str):
        self.root = root
        self.data: Dict[str, Any] = {
            "pipeline": {},
            "env": {},
            "nodes": [],
            "artifacts": {},
            "start_time": time.time(),
        }

    def set_pipeline(self, meta: Dict[str, Any]):
        self.data["pipeline"] = meta

    def set_env(self, env: Dict[str, Any]):
        self.data["env"] = env

    def add_node(self, entry: Dict[str, Any]):
        self.data["nodes"].append(entry)

    def add_artifact(self, label: str, art: Artifact):
        self.data["artifacts"][label] = asdict(art)

    def write(self):
        path = os.path.join(self.root, "manifest.json")
        _ensure_dir(path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

# ---------- parameter expansion (sweeps) ----------
def expand_sweeps(nodes: List[Node]) -> Tuple[List[Node], List[Dict[str, Any]]]:
    combos: List[Dict[str, Any]] = [{}]  # start with empty context
    for n in nodes:
        if n.sweep is None:
            continue
        if isinstance(n.sweep, dict) and "grid" in n.sweep:
            grid = n.sweep["grid"]
            # Cartesian product
            keys = list(grid.keys())
            vals = [list(v) for v in grid.values()]
            new_combos: List[Dict[str, Any]] = []
            def _rec(idx: int, cur: Dict[str, Any]):
                if idx == len(keys):
                    new_combos.append(cur.copy()); return
                k = keys[idx]
                for v in vals[idx]:
                    cur2 = cur.copy()
                    cur2[n.id] = {k: v} if n.id not in cur2 else {**cur2[n.id], k: v}
                    _rec(idx+1, cur2)
            _rec(0, {})
            # merge with existing
            merged: List[Dict[str, Any]] = []
            for base in combos:
                for add in new_combos:
                    m = json.loads(_json_dumps_sorted({**base, **add}))
                    merged.append(m)
            combos = merged
        elif isinstance(n.sweep, dict) and "sets" in n.sweep:
            sets = n.sweep["sets"]  # list of {name, params}
            merged = []
            for base in combos:
                for s in sets:
                    cur = dict(base)
                    cur[n.id] = s.get("params", {})
                    merged.append(cur)
            combos = merged
        else:
            raise ValueError(f"Invalid sweep spec on node '{n.id}'")
    return nodes, combos

# ---------- function invocation + validation ----------
def _function_signature_hash(fn: Callable[..., Any]) -> str:
    try:
        src = inspect.getsource(fn)
    except Exception:
        src = f"{fn.__module__}.{getattr(fn,'__name__','unknown')}"
    try:
        sig = str(inspect.signature(fn))
    except Exception:
        sig = ""
    return _sha256_obj({"src": src, "sig": sig})

def _validate_params(fn: Callable[..., Any], params: Dict[str, Any], strict: bool):
    try:
        sig = inspect.signature(fn)
    except Exception:
        return
    if strict:
        allowed = set(p.name for p in sig.parameters.values() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
        extra = set(params.keys()) - allowed
        if extra and not has_var_kw:
            raise TypeError(f"Unknown parameters for {fn.__name__}: {sorted(extra)}")

def _validate_requires(arr: np.ndarray, req: Optional[Requires], strict: bool, node_id: str):
    if req is None:
        return
    if req.spatial_dim is not None:
        dim = _infer_dim(arr)
        if dim not in set(req.spatial_dim):
            raise ValueError(f"[{node_id}] spatial_dim requirement {req.spatial_dim}, got {dim}")
    if req.binary:
        if not _is_binary(arr):
            raise ValueError(f"[{node_id}] expects binary mask (0/1)")
    if req.labeled:
        if not _is_labeled(arr):
            raise ValueError(f"[{node_id}] expects integer labels with >2 classes")

# ---------- env/version snapshot ----------
def _env_snapshot() -> Dict[str, Any]:
    pkgs = ["numpy","scipy","scikit-image","scikit-learn","matplotlib","porespy","zarr","numcodecs","tifffile","graphviz","typer","pydantic","PyYAML"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = _ilm.version(p)
        except Exception:
            pass
    return {
        "cherry_version": CHERRY_VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions
    }

# ---------- runner ----------
class Runner:
    def __init__(self, cfg: Config, outdir: Optional[str] = None):
        self.cfg = cfg
        self.pipe: Pipeline = cfg.pipeline
        self.root = outdir or os.path.join(self.pipe.outputs_dir, self.pipe.name)
        os.makedirs(self.root, exist_ok=True)
        self.store = ArtifactStore(self.root)
        self.cache = CacheIndex(os.path.join(self.root, "cache_index.json"))
        self.manifest = Manifest(self.root)
        self.manifest.set_pipeline({
            "name": self.pipe.name,
            "random_state": self.pipe.random_state,
            "strict": self.pipe.strict,
            "cache": self.pipe.cache,
            "run_dir": self.root
        })
        self.manifest.set_env(_env_snapshot())
        self.logger = JSONLogger(os.path.join(self.root, "logs", "run.log"))
        self.logger.log("run_start", pipeline=self.pipe.name, root=self.root)

    # ---- graph utils ----
    def _toposort(self, nodes: List[Node]) -> List[Node]:
        # Keep declared order; validate dangling inputs progressively.
        produced: set = set()
        ordered: List[Node] = []
        for n in nodes:
            for lbl in n.inputs:
                if lbl not in produced:
                    # allow external inputs if label begins with "$"
                    pass
            ordered.append(n)
            produced.update(list(n.outputs.keys()) if n.outputs else [n.id])  # tolerate implicit label
        return ordered

    def _producer_map(self, nodes: List[Node]) -> Dict[str, str]:
        """label -> producing node id"""
        produced: Dict[str, str] = {}
        for n in nodes:
            outs = list(n.outputs.keys()) if n.outputs else [n.id]
            for o in outs:
                produced[o] = n.id
        return produced

    def render_dag(self, nodes: List[Node]) -> Optional[str]:
        """Render DAG to dag.png (and dag.dot) in run root, return PNG path or None."""
        dot_path = os.path.join(self.root, "dag.dot")
        png_path = os.path.join(self.root, "dag.png")
        prod = self._producer_map(nodes)
        edges: List[Tuple[str,str,str]] = []  # (src, dst, label)

        # compute edges by linking input labels to producing node
        for n in nodes:
            for lbl in n.inputs:
                src = prod.get(lbl)
                if src:
                    edges.append((src, n.id, lbl))

        # write DOT regardless of python-graphviz presence
        lines = ["digraph G {", 'rankdir=LR;', 'node [shape=box, style="rounded,filled", fillcolor="#EEF2F7"];']
        for n in nodes:
            label = f"{n.id}\\n{n.fn}"
            lines.append(f'"{n.id}" [label="{label}"];')
        for (s,d,lbl) in edges:
            lines.append(f'"{s}" -> "{d}" [label="{lbl}"];')
        lines.append("}")
        with open(dot_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        if _HAS_GRAPHVIZ:
            try:
                g = Digraph(format="png")
                g.attr(rankdir="LR")
                for n in nodes:
                    g.node(n.id, label=f"{n.id}\n{n.fn}", shape="box", style="rounded,filled", fillcolor="#EEF2F7")
                for (s,d,lbl) in edges:
                    g.edge(s, d, label=lbl)
                g.render(filename=os.path.join(self.root, "dag"), cleanup=True)
                return png_path
            except Exception as e:
                self.logger.log("dag_render_error", error=str(e))
                return None
        else:
            self.logger.log("dag_render_skipped", reason="python-graphviz unavailable")
            return None

    def _render_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        # Resolve ${inputs.xxx} variables
        s = _json_dumps_sorted(params)
        for k, v in (self.cfg.inputs or {}).items():
            s = s.replace("${inputs."+str(k)+"}", str(v))
        return json.loads(s)

    # ---- execute one run with param overrides from sweep ----
    def run_once(self, sweep_overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Artifact]:
        nodes = self._toposort(self.cfg.graph)
        self.render_dag(nodes)  # try to render upfront
        artifacts: Dict[str, Artifact] = {}
        for node in nodes:
            fn = _resolve_fn(node.fn)
            params = self._render_params(node.params)
            if sweep_overrides and node.id in sweep_overrides:
                params = {**params, **sweep_overrides[node.id]}
            _validate_params(fn, params, self.pipe.strict)

            # prepare cache key
            input_hashes = []
            for lbl in node.inputs:
                if lbl not in artifacts:
                    raise KeyError(f"Input artifact '{lbl}' for node '{node.id}' not found")
                input_hashes.append(artifacts[lbl].hash or artifacts[lbl].path)

            fn_hash = _function_signature_hash(fn)
            ck = _sha256_obj({
                "node_id": node.id, "fn": node.fn, "fn_hash": fn_hash,
                "params": params, "inputs": input_hashes
            })

            use_cache = (node.cache != "off" and self.pipe.cache != "off")
            hit = self.cache.get(ck) if use_cache else None

            if hit:
                # revive artifacts
                for out_label, meta in hit.get("outputs", {}).items():
                    art = Artifact(**meta)
                    artifacts[out_label] = art
                self.manifest.add_node({
                    "id": node.id, "fn": node.fn, "cached": True, "cache_key": ck,
                    "params": params, "time_ms": 0
                })
                self.logger.log("node_cached", node_id=node.id, fn=node.fn)
                continue

            # gather inputs
            inputs_data: List[Any] = []
            for lbl in node.inputs:
                a = artifacts[lbl]
                if a.type == "array":
                    if a.path.endswith(".npz"):
                        arr = np.load(a.path)["arr"]
                    elif a.path.endswith(".zarr"):
                        import zarr as _z
                        arr = _z.open(a.path, mode="r")[:]
                    else:
                        arr = np.load(a.path, allow_pickle=False)
                    inputs_data.append(arr)
                elif a.type == "table":
                    inputs_data.append(dict(np.load(a.path)))
                elif a.type == "json":
                    with open(a.path, "r", encoding="utf-8") as f:
                        inputs_data.append(json.load(f))
                elif a.type == "path":
                    inputs_data.append(a.path)
                elif a.type == "figure":
                    inputs_data.append(a.path)
                else:
                    inputs_data.append(a.path)

            # strict requires: check first array input if any
            if node.requires and inputs_data:
                first_arr = None
                for x in inputs_data:
                    if isinstance(x, np.ndarray):
                        first_arr = x; break
                    if isinstance(x, dict):
                        for key in ("array","arr","hist","data"):
                            if key in x and isinstance(x[key], np.ndarray):
                                first_arr = x[key]; break
                if first_arr is not None:
                    _validate_requires(first_arr, node.requires, self.pipe.strict, node.id)

            self.logger.log("node_start", node_id=node.id, fn=node.fn, params=params)
            t0 = time.time()
            # invoke function
            result = fn(*inputs_data, **params)
            dt_ms = int((time.time() - t0) * 1000)
            self.logger.log("node_end", node_id=node.id, ms=dt_ms)

            # persist outputs
            out_metas: Dict[str, Any] = {}
            if not node.outputs:
                label = f"{node.id}"
                art = self._persist_guess(label, result, node)
                artifacts[label] = art
                self.manifest.add_artifact(label, art)
                out_metas[label] = asdict(art)
            else:
                if len(node.outputs) == 1:
                    out_label = list(node.outputs.keys())[0]
                    art = self._persist_declared(out_label, node.outputs[out_label], result, node)
                    artifacts[out_label] = art
                    self.manifest.add_artifact(out_label, art)
                    out_metas[out_label] = asdict(art)
                else:
                    if not isinstance(result, dict):
                        raise TypeError(f"Node '{node.id}' declared multiple outputs but function did not return dict")
                    for out_label, out_type in node.outputs.items():
                        if out_label not in result:
                            raise KeyError(f"Node '{node.id}' missing key '{out_label}' in returned dict")
                        art = self._persist_declared(out_label, out_type, result[out_label], node)
                        artifacts[out_label] = art
                        self.manifest.add_artifact(out_label, art)
                        out_metas[out_label] = asdict(art)

            # record node
            self.manifest.add_node({
                "id": node.id, "fn": node.fn, "cached": False, "cache_key": ck,
                "params": params, "time_ms": dt_ms
            })
            # update cache
            if use_cache:
                self.cache.set(ck, {"outputs": out_metas})
                self.cache.save()

        self.manifest.data["end_time"] = time.time()
        self.manifest.write()
        self.logger.log("run_end", root=self.root, seconds=int(self.manifest.data["end_time"] - self.manifest.data["start_time"]))
        return artifacts

    def _persist_guess(self, label: str, result: Any, node: Node) -> Artifact:
        if isinstance(result, np.ndarray):
            return self.store.save_array(label, result)
        if isinstance(result, dict) and all(isinstance(v, np.ndarray) for v in result.values()):
            return self.store.save_table(label, result)
        save_path = node.params.get("save_path")
        if save_path and os.path.exists(save_path):
            return self.store.register_figure(label, save_path)
        return self.store.save_json(label, result)

    def _persist_declared(self, label: str, out_type: str, obj: Any, node: Node) -> Artifact:
        if out_type == "array":
            if not isinstance(obj, np.ndarray):
                raise TypeError(f"[{node.id}] output '{label}' expected array")
            return self.store.save_array(label, obj)
        if out_type == "table":
            if not isinstance(obj, dict):
                raise TypeError(f"[{node.id}] output '{label}' expected dict(table)")
            return self.store.save_table(label, {k: np.asarray(v) for k,v in obj.items()})
        if out_type == "json":
            return self.store.save_json(label, obj)
        if out_type == "figure":
            path = node.params.get("save_path")
            if not path:
                raise ValueError(f"[{node.id}] figure output requires 'save_path' in params")
            return self.store.register_figure(label, path)
        if out_type == "path":
            if not isinstance(obj, str):
                raise TypeError(f"[{node.id}] output '{label}' expected path string")
            return Artifact(id=label, type="path", path=obj, hash=_sha256_obj({"path": obj}))
        raise ValueError(f"Unknown output type '{out_type}'")
