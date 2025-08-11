from __future__ import annotations
from typing import Optional, Dict, Any, List
import os, json, datetime, glob
from .config import Config
from .core import Runner, expand_sweeps
from .report import write_html_report

def load_config(path: str) -> Config:
    import yaml
    from .config import Config as _Cfg
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _Cfg(**raw)

def run_pipeline(config_path: str, outdir: Optional[str] = None, resume: bool = False) -> Dict[str, Any]:
    cfg = load_config(config_path)
    # stamp a unique run directory within outdir/name
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = outdir or os.path.join(cfg.pipeline.outputs_dir, cfg.pipeline.name)
    run_root = os.path.join(root, f"run-{timestamp}")
    os.makedirs(run_root, exist_ok=True)

    # Dump resolved config copy
    with open(os.path.join(run_root, "config.yaml"), "w", encoding="utf-8") as f:
        try:
            import yaml
            yaml.safe_dump(json.loads(json.dumps(cfg.dict(), default=str)), f, sort_keys=False)
        except Exception:
            f.write(json.dumps(cfg.dict(), indent=2, default=str))

    runner = Runner(cfg, outdir=run_root)

    # Expand sweeps
    nodes, combos = expand_sweeps(cfg.graph)
    # If no sweeps, run once
    if not combos:
        arts = runner.run_once()
        # write HTML report
        write_html_report(run_root)
        return {"root": run_root, "artifacts": {k: v.__dict__ for k,v in arts.items()}}

    # Multi-run: one subfolder per combo
    results = []
    for i, combo in enumerate(combos):
        sub = os.path.join(run_root, f"sweep-{i:03d}")
        os.makedirs(sub, exist_ok=True)
        sub_runner = Runner(cfg, outdir=sub)
        arts = sub_runner.run_once(combo)
        # write per-sweep report
        write_html_report(sub)
        results.append({
            "sweep_index": i,
            "overrides": combo,
            "artifacts": {k: v.__dict__ for k,v in arts.items()},
            "root": sub
        })

    # write an index & parent report
    with open(os.path.join(run_root, "sweep_index.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # parent HTML index links to sub-reports
    index_html = os.path.join(run_root, "report.html")
    with open(index_html, "w", encoding="utf-8") as f:
        f.write("<html><head><meta charset='utf-8'><title>Cherry Sweep Report</title></head><body>")
        f.write("<h1>Cherry Sweep Report</h1>")
        f.write("<ul>")
        for r in results:
            rel = os.path.relpath(os.path.join(r["root"], "report.html"), run_root)
            f.write(f"<li> Sweep {r['sweep_index']:03d} — <a href='{rel}'>report</a></li>")
        f.write("</ul></body></html>")
    return {"root": run_root, "sweeps": results}
