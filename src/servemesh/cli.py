"""Command line: ``servemesh serve | replica | bench | loadtest``."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="SLO-aware routing for self-hosted LLM inference replicas.")


@app.command()
def serve(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False,
                                help="Router configuration (YAML)."),
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Run the HTTP router."""
    import uvicorn

    from .config import load
    from .server import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(create_app(load(config)), host=host, port=port, log_level="info")


@app.command()
def replica(
    port: int = typer.Option(9001, help="Bind port."),
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    model: str = typer.Option("base", help="Base model name to serve."),
    adapters: str = typer.Option("", help="Comma-separated adapter names."),
    profile: str = typer.Option("", help="Engine profile overrides as JSON."),
    replica_id: str = typer.Option("sim", "--id", help="Replica name in logs."),
    allow_faults: bool = typer.Option(False, help="Enable POST /admin/fault."),
) -> None:
    """Run a simulated inference replica (OpenAI-compatible)."""
    import uvicorn

    from .engine import EngineProfile
    from .replica_server import create_replica_app

    prof = EngineProfile.from_dict(json.loads(profile)) if profile else EngineProfile()
    names = [a for a in adapters.split(",") if a]
    uvicorn.run(create_replica_app(model, names, prof, allow_faults=allow_faults,
                                   replica_id=replica_id),
                host=host, port=port, log_level="warning")


@app.command()
def bench(
    out: Path = typer.Option(Path("results"), help="Directory for benchmark.json/.md."),
    only: str = typer.Option("", help="Comma-separated suites to run."),
    gate: bool = typer.Option(False, help="Exit non-zero if a requirement fails."),
) -> None:
    """Run the benchmark suites on the simulator."""
    from .bench.run import run_all

    suites = [s for s in only.split(",") if s] or None
    report = run_all(out, suites)
    failed = [g for g in report["gate"] if not g["passed"]]
    for g in report["gate"]:
        typer.echo(f"{'PASS' if g['passed'] else 'FAIL'}  {g['name']}: {g['detail']}")
    if gate and failed:
        raise typer.Exit(1)


@app.command()
def loadtest(
    url: str = typer.Option("http://127.0.0.1:8000", help="Router or replica base URL."),
    key: str = typer.Option(..., envvar="SERVEMESH_KEY", help="API key."),
    model: str = typer.Option("base", help="Model name."),
    rps: float = typer.Option(5.0, help="Interactive requests per second."),
    duration: float = typer.Option(60.0, help="Seconds of arrivals."),
    batch_rate: float = typer.Option(0.0, help="Batch requests per second."),
    slo_ttft: float = typer.Option(1.5, help="Interactive TTFT objective in seconds."),
    seed: int = typer.Option(1, help="Workload seed."),
) -> None:
    """Replay the benchmark workload against a live endpoint."""
    from .loadtest import run

    result = asyncio.run(run(url, key, model, rps, duration, seed=seed, slo_ttft_s=slo_ttft,
                             batch_rate=batch_rate))
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    app()
