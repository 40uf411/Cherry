from __future__ import annotations
import os, json, glob, html
from typing import Dict, Any, List

def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _exists(path: str) -> bool:
    return os.path.exists(path)

def _human_seconds(s: float) -> str:
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    if h: return f"{h:d}h {m:d}m {s:d}s"
    if m: return f"{m:d}m {s:d}s"
    return f"{s:d}s"

def write_html_report(run_root: str) -> str:
    """
    Create an HTML report for a given run_root.
    - Includes DAG image if available
    - Summarizes nodes & timings
    - Lists artifacts and figures
    - Links logs and config
    """
    manifest_path = os.path.join(run_root, "manifest.json")
    if not _exists(manifest_path):
        # nothing to report
        return ""
    m = _read_json(manifest_path)
    cfg_path = os.path.join(run_root, "config.yaml")
    dag_png = os.path.join(run_root, "dag.png")
    log_path = os.path.join(run_root, "logs", "run.log")

    # Collect figures
    figures_dir = os.path.join(run_root, "figures")
    figs = []
    if os.path.isdir(figures_dir):
        figs = sorted(glob.glob(os.path.join(figures_dir, "*.png")))

    # Tables
    tables_dir = os.path.join(run_root, "tables")
    tabs = []
    if os.path.isdir(tables_dir):
        tabs = sorted(glob.glob(os.path.join(tables_dir, "*.npz")))

    # Build HTML
    html_path = os.path.join(run_root, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<!doctype html><html><head><meta charset='utf-8'>")
        f.write("<title>Cherry Report</title>")
        f.write("""
<style>
body {font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 20px; color: #222;}
h1,h2,h3 {margin: 0.3em 0;}
small{color:#666;}
.code {background:#f7f7f9; padding: 8px; border-radius: 6px; border: 1px solid #eee; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: pre-wrap;}
table {border-collapse: collapse; width: 100%; margin: 8px 0 16px;}
th, td {border: 1px solid #e5e7eb; padding: 6px 8px; font-size: 13px;}
th {background: #f3f4f6; text-align: left;}
.grid {display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px;}
.figure {border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px;}
.figure img {max-width: 100%; height: auto; display: block;}
.badge {display:inline-block; padding:2px 6px; border-radius:12px; font-size:11px; background:#eef2f7;}
.kv {margin: 0; padding: 0;}
.kv li {list-style:none; margin: 2px 0;}
</style>
        """)
        f.write("</head><body>")
        f.write("<h1>Cherry Run Report</h1>")

        # Pipeline summary
        pipe = m.get("pipeline", {})
        f.write("<h2>Pipeline</h2>")
        f.write("<ul class='kv'>")
        f.write(f"<li><b>Name:</b> {html.escape(str(pipe.get('name','')))}</li>")
        f.write(f"<li><b>Strict:</b> {html.escape(str(pipe.get('strict')))}</li>")
        f.write(f"<li><b>Cache:</b> {html.escape(str(pipe.get('cache')))}</li>")
        f.write(f"<li><b>Random State:</b> {html.escape(str(pipe.get('random_state')))}</li>")
        dur = (m.get("end_time", 0) - m.get("start_time", 0)) if m.get("end_time") else 0
        f.write(f"<li><b>Duration:</b> {_human_seconds(dur)}</li>")
        f.write("</ul>")

        # Env versions
        env = m.get("env", {})
        f.write("<h2>Environment</h2>")
        f.write("<ul class='kv'>")
        f.write(f"<li><b>Cherry:</b> {html.escape(str(env.get('cherry_version','')))}</li>")
        f.write(f"<li><b>Python:</b> {html.escape(str(env.get('python','')))}</li>")
        f.write(f"<li><b>Platform:</b> {html.escape(str(env.get('platform','')))}</li>")
        pkgs = env.get("packages", {})
        if pkgs:
            f.write("<li><b>Packages:</b><div class='code'>")
            f.write("\n".join(f"{k}: {v}" for k,v in pkgs.items()))
            f.write("</div></li>")
        f.write("</ul>")

        # DAG
        f.write("<h2>DAG</h2>")
        if _exists(dag_png):
            rel = os.path.basename(dag_png)
            f.write(f"<img src='{rel}' alt='DAG' style='max-width:100%; border:1px solid #eee; border-radius:6px'/>")
        else:
            f.write("<p><i>No DAG image available.</i></p>")

        # Nodes table
        f.write("<h2>Nodes</h2>")
        f.write("<table><thead><tr><th>#</th><th>ID</th><th>Function</th><th>Cached</th><th>Time</th><th>Params</th></tr></thead><tbody>")
        for i, n in enumerate(m.get("nodes", [])):
            params = html.escape(json.dumps(n.get("params", {}), ensure_ascii=False))
            f.write(f"<tr><td>{i}</td><td>{html.escape(n.get('id',''))}</td><td>{html.escape(n.get('fn',''))}</td>"
                    f"<td>{'✅' if n.get('cached') else '—'}</td><td>{n.get('time_ms',0)} ms</td><td><div class='code'>{params}</div></td></tr>")
        f.write("</tbody></table>")

        # Artifacts
        f.write("<h2>Artifacts</h2>")
        arts = m.get("artifacts", {})
        if arts:
            f.write("<table><thead><tr><th>Label</th><th>Type</th><th>Path</th><th>Shape</th><th>Hash</th></tr></thead><tbody>")
            for k, a in arts.items():
                shape = a.get("shape")
                f.write(f"<tr><td>{html.escape(k)}</td><td><span class='badge'>{html.escape(a.get('type',''))}</span></td>"
                        f"<td>{html.escape(str(a.get('path','')))}</td>"
                        f"<td>{html.escape(str(tuple(shape) if shape else ''))}</td>"
                        f"<td><code>{html.escape(str(a.get('hash',''))[:16])}…</code></td></tr>")
            f.write("</tbody></table>")
        else:
            f.write("<p><i>No artifacts recorded.</i></p>")

        # Figures gallery
        f.write("<h2>Figures</h2>")
        if figs:
            f.write("<div class='grid'>")
            for fp in figs:
                rel = os.path.join("figures", os.path.basename(fp))
                f.write(f"<div class='figure'><img src='{rel}'/><div><small>{html.escape(os.path.basename(fp))}</small></div></div>")
            f.write("</div>")
        else:
            f.write("<p><i>No figures.</i></p>")

        # Tables list
        f.write("<h2>Tables</h2>")
        if tabs:
            f.write("<ul>")
            for tp in tabs:
                rel = os.path.join("tables", os.path.basename(tp))
                f.write(f"<li><a href='{rel}'>{html.escape(os.path.basename(tp))}</a></li>")
            f.write("</ul>")
        else:
            f.write("<p><i>No tables.</i></p>")

        # Links
        f.write("<h2>Files</h2><ul>")
        if _exists(cfg_path):
            f.write(f"<li><a href='config.yaml'>config.yaml</a></li>")
        if _exists(manifest_path):
            f.write(f"<li><a href='manifest.json'>manifest.json</a></li>")
        if _exists(log_path):
            f.write(f"<li><a href='logs/run.log'>logs/run.log</a></li>")
        f.write("</ul>")

        f.write("</body></html>")
    return html_path
