from __future__ import annotations
import typer
from typing import Optional
from .runner import run_pipeline
from . import __version__ as CHERRY_VERSION

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Cherry — microstructure pipelines")

@app.command("run")
def cmd_run(
    config: str = typer.Option(..., "--config", "-c", help="Path to pipeline YAML"),
    outdir: Optional[str] = typer.Option(None, "--out", "-o", help="Base output directory"),
    resume: bool = typer.Option(False, "--resume", help="(Reserved) Resume a previous run"),
):
    """Run a Cherry pipeline from YAML configuration."""
    res = run_pipeline(config, outdir=outdir, resume=resume)
    typer.echo(res["root"])

@app.callback()
def _version_callback(
    version: Optional[bool] = typer.Option(
        None, "--version", callback=lambda v: (_print_version() if v else None), is_eager=True, help="Show Cherry version and exit"
    )
):
    return

def _print_version():
    typer.echo(f"cherry-cli {CHERRY_VERSION}")
    raise typer.Exit()

def main():
    app()

if __name__ == "__main__":
    main()
