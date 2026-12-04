"""`saha`: one CLI for the Mac (MPS) and Colab (CUDA). Run `saha --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from saha_ml import __version__

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="6v6 halı saha match analytics: video in, published stats out.",
)
contract_app = typer.Typer(
    no_args_is_help=True, help="Data contract: export schemas, validate match folders."
)
fixtures_app = typer.Typer(
    no_args_is_help=True, help="Synthetic fixture data for building the website."
)
config_app = typer.Typer(no_args_is_help=True, help="YAML configs (pitch, rules).")
app.add_typer(contract_app, name="contract")
app.add_typer(fixtures_app, name="fixtures")
app.add_typer(config_app, name="config")

CheckOption = Annotated[
    bool, typer.Option("--check", help="Only report stale files (exit 1); write nothing.")
]


def _show(path: Path) -> str:
    from saha_ml.paths import repo_root

    try:
        return str(path.relative_to(repo_root()))
    except ValueError:
        return str(path)


def _sync(files: dict[Path, str], *, check: bool, what: str, fix: str) -> None:
    from saha_ml.jsonio import sync_files

    changed = sync_files(files, check=check)
    if check:
        for path in changed:
            typer.echo(f"stale: {_show(path)}")
        if changed:
            typer.echo(f"{what} is out of date: run `{fix}`.", err=True)
            raise typer.Exit(1)
        typer.echo(f"{what} is up to date ({len(files)} files).")
        return
    for path in changed:
        typer.echo(f"wrote {_show(path)}")
    typer.echo(f"{what}: {len(changed)} of {len(files)} files changed.")


@app.command()
def version() -> None:
    """Print the pipeline version."""
    typer.echo(__version__)


@contract_app.command("export")
def contract_export(check: CheckOption = False) -> None:
    """Write JSON Schema + zod/TS types into packages/contract from the Pydantic models."""
    from saha_ml.schemas.export import render_contract

    _sync(render_contract(), check=check, what="contract", fix="make contract")


@contract_app.command("validate")
def contract_validate(
    match_dir: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Folder with match.json, events.json, stats.json"
        ),
    ],
) -> None:
    """Validate one match folder: each file against its schema, then the cross-file rules."""
    from saha_ml.config import load_rules
    from saha_ml.schemas.bundle import BundleError, check_bundle, load_bundle

    try:
        bundle = load_bundle(match_dir)
    except BundleError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    report = check_bundle(bundle, max_players_per_team=load_rules().players_per_team)
    for warning in report.warnings:
        typer.echo(f"warning: {warning}")
    for error in report.errors:
        typer.echo(f"error: {error}", err=True)
    if not report.ok:
        raise typer.Exit(1)
    typer.echo(
        f"{match_dir}: OK ({len(bundle.events.events)} events, "
        f"{len(bundle.match.participants)} participants, {len(report.warnings)} warnings)"
    )


@fixtures_app.command("build")
def fixtures_build(check: CheckOption = False) -> None:
    """Regenerate the synthetic fixture match in packages/contract/fixtures."""
    from saha_ml.fixtures import render_fixtures

    _sync(render_fixtures(), check=check, what="fixtures", fix="make fixtures")


@config_app.command("check")
def config_check() -> None:
    """Load and validate every YAML config."""
    from pydantic import ValidationError

    from saha_ml.config import PitchConfig, RulesConfig, load_yaml
    from saha_ml.paths import config_dir

    failed = False
    for kind, model in (("pitch", PitchConfig), ("rules", RulesConfig)):
        for path in sorted((config_dir() / kind).glob("*.yaml")):
            try:
                config = model.model_validate(load_yaml(path))
            except (ValidationError, ValueError) as exc:
                typer.echo(f"error: {_show(path)}: {exc}", err=True)
                failed = True
                continue
            if isinstance(config, PitchConfig):
                scale = "measured" if config.measured else "NOT measured (estimates/placeholders)"
                typer.echo(
                    f"ok  {_show(path)}: {config.length_m:g} x {config.width_m:g} m, {scale}, "
                    f"{len(config.keypoint_coords())} keypoints"
                )
            elif isinstance(config, RulesConfig):
                unknown = [
                    name
                    for name in (
                        "ball_off_wall_in_play",
                        "rolling_substitutions",
                        "knockout_extra_time",
                        "penalty_shootout",
                    )
                    if getattr(config, name) is None
                ]
                if config.restarts.corner is None:
                    unknown.insert(0, "corners")
                typer.echo(
                    f"ok  {_show(path)}: {config.players_per_team}v{config.players_per_team}, "
                    f"{config.periods} x {config.period_length_min:g} min "
                    f"(rates per {config.rate_basis_min:g} min); unknown: {', '.join(unknown) or 'none'}"
                )
    if failed:
        raise typer.Exit(1)


def _not_yet(command: str, phase: str) -> None:
    typer.echo(
        f"`saha {command}` is not built yet: it arrives in Phase {phase} "
        "(docs/PROJECT_BRIEF.md, section 10).",
        err=True,
    )
    raise typer.Exit(2)


@app.command()
def ingest(url: Annotated[str, typer.Argument(help="YouTube URL of a match")]) -> None:
    """Download and normalize a match video (Phase M1)."""
    _not_yet("ingest", "M1")


@app.command("run-match")
def run_match(match: Annotated[str, typer.Argument(help="Match id")]) -> None:
    """Run the pipeline on one match, chunked and resumable (Phases M2-M6)."""
    _not_yet("run-match", "M2")


@app.command()
def review(what: Annotated[str, typer.Argument(help="What to review, e.g. identities")]) -> None:
    """Open a local review tool on localhost (Phase M4)."""
    _not_yet("review", "M4")


@app.command()
def publish(match: Annotated[str, typer.Argument(help="Match id")]) -> None:
    """Validate a processed match and push it to the website (Phase W3)."""
    _not_yet("publish", "W3")


@app.command()
def train(model: Annotated[str, typer.Argument(help="Which model, e.g. detector")]) -> None:
    """Train a model in Colab (Phase M2+)."""
    _not_yet("train", "M2")


@app.command("eval")
def eval_(match: Annotated[str, typer.Argument(help="Golden match id")]) -> None:
    """Write the evaluation report for a hand-labeled match (Phase M2+)."""
    _not_yet("eval", "M2")
