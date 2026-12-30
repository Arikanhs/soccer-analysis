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
render_app = typer.Typer(no_args_is_help=True, help="Review videos and debug overlays.")
cvat_app = typer.Typer(no_args_is_help=True, help="Our local CVAT labeling server (ADR 0005).")
app.add_typer(config_app, name="config")
app.add_typer(render_app, name="render")
app.add_typer(cvat_app, name="cvat")
detect_app = typer.Typer(no_args_is_help=True, help="Detection (Phase M2).")
app.add_typer(detect_app, name="detect")
ball_app = typer.Typer(no_args_is_help=True, help="The multi-frame ball model (Phase M2).")
app.add_typer(ball_app, name="ball")
pitch_app = typer.Typer(no_args_is_help=True, help="Pitch registration (Phase M3).")
app.add_typer(pitch_app, name="pitch")
identity_app = typer.Typer(no_args_is_help=True, help="Who is who (Phase M4).")
app.add_typer(identity_app, name="identity")
numbers_app = typer.Typer(no_args_is_help=True, help="Shirt numbers (Phase M4).")
app.add_typer(numbers_app, name="numbers")
events_app = typer.Typer(no_args_is_help=True, help="Touches, passes and shots (Phase M5).")
app.add_typer(events_app, name="events")
videos_app = typer.Typer(no_args_is_help=True, help="Our channel's match videos.")
app.add_typer(videos_app, name="videos")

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
    report = check_bundle(bundle, max_players_per_team=load_rules().max_players_on_pitch)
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
    """Regenerate the synthetic fixture matches in packages/contract/fixtures."""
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
    from saha_ml.ball.config import BallConfig
    from saha_ml.detect.bakeoff import DetectConfig
    from saha_ml.events.config import EventsConfig
    from saha_ml.identity.config import IdentityConfig
    from saha_ml.ingest.sampler import GoldenConfig, SamplerConfig
    from saha_ml.ingest.settings import IngestConfig
    from saha_ml.labeling.cvat import CvatConfig
    from saha_ml.numbers.config import NumbersConfig
    from saha_ml.pitch.config import KeypointsConfig
    from saha_ml.pitch.fit import CameraFitConfig
    from saha_ml.pitch.positions import PositionsConfig
    from saha_ml.progress import ProgressConfig
    from saha_ml.quality.settings import QualityConfig
    from saha_ml.stats.config import StatsConfig
    from saha_ml.team.config import TeamsConfig
    from saha_ml.track.config import TrackConfig

    for name, stage_model in (
        ("cvat", CvatConfig),
        ("ingest", IngestConfig),
        ("quality", QualityConfig),
        ("sampler", SamplerConfig),
        ("golden", GoldenConfig),
        ("detect", DetectConfig),
        ("track", TrackConfig),
        ("ball", BallConfig),
        ("keypoints", KeypointsConfig),
        ("camera_fit", CameraFitConfig),
        ("positions", PositionsConfig),
        ("teams", TeamsConfig),
        ("identity", IdentityConfig),
        ("numbers", NumbersConfig),
        ("events", EventsConfig),
        ("stats", StatsConfig),
        ("progress", ProgressConfig),
    ):
        path = config_dir() / f"{name}.yaml"
        try:
            stage_model.model_validate(load_yaml(path))
        except (ValidationError, ValueError, OSError) as exc:
            typer.echo(f"error: {_show(path)}: {exc}", err=True)
            failed = True
            continue
        typer.echo(f"ok  {_show(path)}")
    if failed:
        raise typer.Exit(1)


def _not_yet(command: str, phase: str) -> None:
    typer.echo(
        f"`saha {command}` is not built yet: it arrives in Phase {phase} "
        "(docs/PROJECT_BRIEF.md, section 10).",
        err=True,
    )
    raise typer.Exit(2)


def _record_progress() -> None:
    """Add the run's results to the accuracy history. The run itself already succeeded, so a
    problem here is only reported."""
    from saha_ml.progress import files, sync

    try:
        new = sync(log=typer.echo)
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"warning: the accuracy history wasn't updated ({exc}); run `saha progress`")
        return
    typer.echo(f"accuracy history: {len(new)} new results, {_show(files()[1])}")


@app.command()
def progress() -> None:
    """Add every measured result on disk to the accuracy history (docs/metrics.jsonl) and rewrite
    its page (docs/metrics.md): reports, training runs (models/) and tracking runs."""
    _record_progress()


@app.command()
def ingest(
    url: Annotated[str, typer.Argument(help="YouTube URL of a match")],
    match_id: Annotated[
        str, typer.Option("--match-id", help="Folder name for the match, e.g. 2026-12-02")
    ],
    force: Annotated[bool, typer.Option("--force", help="Redo even if already ingested.")] = False,
) -> None:
    """Download a match video and prepare video.mp4 + proxy.mp4 in data/videos/<match-id>/."""
    from saha_ml.ingest.pipeline import IngestError, ingest
    from saha_ml.media import MediaError

    try:
        ingest(url, match_id, force=force, log=typer.echo)
    except (IngestError, MediaError, ValueError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("sample-frames")
def sample_frames(
    name: Annotated[str, typer.Option("--name", help="Dataset name, e.g. detect-v1")],
    count: Annotated[
        int | None,
        typer.Option("--count", help="How many frames to pick (default 200; not with --golden)"),
    ] = None,
    holdout: Annotated[
        int,
        typer.Option(
            "--holdout",
            help="Also pick this many frames into <name>-holdout: labeled from scratch, "
            "never trained on, to test models fairly",
        ),
    ] = 0,
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Only these matches (default: every ingested match)"),
    ] = None,
    golden: Annotated[
        bool, typer.Option("--golden", help="Sample the golden matches, for evaluation labels only")
    ] = False,
    purpose: Annotated[str, typer.Option("--purpose", help="What the frames are for")] = "",
    pitch: Annotated[
        bool,
        typer.Option(
            "--pitch",
            help="Frames for pitch keypoints (M3): `saha cvat push` sends them to the pitch project",
        ),
    ] = False,
) -> None:
    """Pick varied frames to label (golden matches: an even grid); saves them to
    data/datasets/<date>_<name>/."""
    from saha_ml.ingest.pipeline import IngestError
    from saha_ml.ingest.sampler import sample_frames as run
    from saha_ml.labeling.cvat import PITCH_KIND

    try:
        run(
            name,
            count=200 if count is None and not golden else count,
            holdout=holdout,
            matches=match,
            golden=golden,
            purpose=purpose,
            kind=PITCH_KIND if pitch else None,
            log=typer.echo,
        )
    except (IngestError, RuntimeError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@cvat_app.command("setup")
def cvat_setup() -> None:
    """Create the labeling projects (with our labels) in CVAT if they don't exist."""
    from saha_ml.labeling.cvat import setup

    try:
        for key, project_id in setup(log=typer.echo).items():
            typer.echo(f"ok  {key}: project id {project_id}")
    except Exception as exc:  # network and API errors from the SDK
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@cvat_app.command("push")
def cvat_push(
    dataset: Annotated[
        Path, typer.Argument(help="Dataset (its name, or its folder) from `saha sample-frames`")
    ],
    project: Annotated[
        str | None,
        typer.Option(
            "--project",
            help="Project key in cvat.yaml (default: ball for ball clips, pitch for "
            "`sample-frames --pitch` frames, else detection)",
        ),
    ] = None,
    prefill: Annotated[
        bool,
        typer.Option(
            "--prefill",
            help="Also upload prefill.json (`saha detect prefill` or `saha ball prefill`)",
        ),
    ] = False,
) -> None:
    """Upload a dataset's frames to CVAT as one labeling task (ball clips: one job per clip)."""
    from saha_ml.labeling.cvat import push

    try:
        push(dataset, project=project, prefill=prefill, log=typer.echo)
    except Exception as exc:  # network and API errors from the SDK
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@cvat_app.command("prefill-points")
def cvat_prefill_points(
    dataset: Annotated[
        Path, typer.Argument(help="Pitch dataset (its name, or its folder), pushed to CVAT")
    ],
) -> None:
    """Upload a pitch dataset's prefill_points.json, for the captain to check: into every job
    that has points in it and that nobody has started (others are left alone)."""
    from saha_ml.labeling.cvat import prefill_points

    try:
        n = prefill_points(dataset, log=typer.echo)
        typer.echo(f"pre-filled {n} points")
    except Exception as exc:  # network and API errors from the SDK
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@cvat_app.command("pull")
def cvat_pull(
    dataset: Annotated[
        Path, typer.Argument(help="Dataset (its name, or its folder) pushed with `saha cvat push`")
    ],
    project: Annotated[
        str | None,
        typer.Option(
            "--project",
            help="Project key in cvat.yaml (default: ball for ball clips, pitch for "
            "`sample-frames --pitch` frames, else detection)",
        ),
    ] = None,
) -> None:
    """Save a task's labels (no images) into the dataset's labels/: CVAT for images 1.1, or for
    ball clips CVAT for video 1.1 with frames.json."""
    from saha_ml.labeling.cvat import pull

    try:
        pull(dataset, project=project, log=typer.echo)
    except Exception as exc:  # network and API errors from the SDK
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


STAGES = (
    "quality", "detect", "ball-model", "track", "pitch-keypoints", "camera-fit", "positions", "teams",
    "appearance", "numbers", "identity", "events", "stats",
)  # fmt: skip
"""Pipeline stages in order. Events: M5 (touches, possession, passes, shots, heatmaps). Stats:
per-player and per-team numbers (running, duels, counts) in the data contract's shape."""


@identity_app.command("quick")
def identity_quick_cmd(
    match: Annotated[str, typer.Argument(help="Match id (ingested; never golden)")],
    force: Annotated[bool, typer.Option("--force", help="Make the crops again")] = False,
) -> None:
    """Find our players fast, without the whole pipeline: the detector on one frame every
    `quick.every_s` seconds, each person cut out and embedded (data/matches/<id>/quick/). The
    teaching page then shows each player rows of the crops that look most like them."""
    from saha_ml.identity.quick import run_quick

    try:
        run_quick(match, force=force, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@identity_app.command("clips")
def identity_clips_cmd(
    matches: Annotated[list[str], typer.Argument(help="Match ids (the catalog's; never golden)")],
    download_only: Annotated[
        bool, typer.Option("--download-only", help="Only download the clips")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Make the crops again")] = False,
) -> None:
    """More shirts, looks and angles of our players from matches not used yet: a few short clips
    of each (`clips` in identity.yaml) downloaded, each person followed through a clip, their
    crops cut and embedded as quick crops with their track (data/matches/<id>/quick/). Named on
    `saha review clips`."""
    from saha_ml.identity.clips import download_clips, run_clips

    for match in matches:
        try:
            if download_only:
                download_clips(match, log=typer.echo)
            else:
                run_clips(match, force=force, log=typer.echo)
        except RuntimeError as exc:
            typer.echo(f"error: {match}: {exc}", err=True)
            raise typer.Exit(1) from exc


@identity_app.command("eval-clips")
def identity_eval_clips_cmd(
    match: Annotated[str, typer.Argument(help="A clips match named on `saha review clips`")],
) -> None:
    """The look models on a clips match the captain named and marked done (the test match is
    never taught): each track named as a new match's would be, from the gallery, against the
    captain's names. Report in data/reports/identity/clips_eval_*, into the accuracy history."""
    from saha_ml.identity.clips import eval_clips
    from saha_ml.progress import add, from_clips_eval

    try:
        path = eval_clips(match, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    add(from_clips_eval(path), log=typer.echo)


@videos_app.command("catalog")
def videos_catalog_cmd(
    channel: Annotated[
        str | None,
        typer.Option("--channel", help="The channel's address (remembered in data/videos/)"),
    ] = None,
) -> None:
    """Every video on our channel and what it is used for (test, training, teaching, not used):
    data/videos/catalog.md and catalog.json, never in git."""
    from saha_ml.ingest.catalog import run_catalog

    try:
        run_catalog(channel, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("run-match")
def run_match(
    match: Annotated[str, typer.Argument(help="Match id (its folder in data/videos)")],
    stage: Annotated[
        list[str] | None,
        typer.Option("--stage", help=f"Run only these stages: {', '.join(STAGES)}."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Recompute even if up to date.")] = False,
    start: Annotated[
        float | None,
        typer.Option(
            "--start",
            help="detect, ball-model, pitch-keypoints: start at this second (an excerpt; "
            "default 0)",
        ),
    ] = None,
    duration: Annotated[
        float | None,
        typer.Option(
            "--duration",
            help="detect, ball-model, pitch-keypoints: only this many seconds (default: to the "
            "end)",
        ),
    ] = None,
    ball_only: Annotated[
        bool,
        typer.Option(
            "--ball-only",
            help="track: rebuild only the ball path (new ball-model dots), keeping the people's "
            "tracks and so the names and teams saved on them",
        ),
    ] = False,
) -> None:
    """Run the pipeline stages on an ingested match. Each stage reuses cached inputs; detect,
    ball-model and pitch-keypoints save their work per minute, so a stopped run picks up where
    it was."""
    from saha_ml.ingest.pipeline import IngestError

    chosen = stage or list(STAGES)
    unknown = [s for s in chosen if s not in STAGES]
    if unknown:
        typer.echo(
            f"error: unknown stage {', '.join(unknown)}; available: {', '.join(STAGES)}", err=True
        )
        raise typer.Exit(1)
    try:
        for name in STAGES:
            if name not in chosen:
                continue
            if name == "quality":
                from saha_ml.quality.run import run_quality

                run_quality(match, force=force, log=typer.echo)
            elif name == "detect":
                from saha_ml.track.detections import run_detect

                run_detect(match, start_s=start, duration_s=duration, force=force, log=typer.echo)
            elif name == "ball-model":
                from saha_ml.track.ball_model import run_ball_model
                from saha_ml.track.config import load_track_config

                if load_track_config().ball_model.run is None:
                    typer.echo("ball_model.run is null in track.yaml: the detector alone")
                    continue
                run_ball_model(
                    match, start_s=start, duration_s=duration, force=force, log=typer.echo
                )
            elif name == "track":
                from saha_ml.track.tracking import run_ball_path, run_track

                (run_ball_path if ball_only else run_track)(match, log=typer.echo)
            elif name == "pitch-keypoints":
                from saha_ml.pitch.config import load_keypoints_config
                from saha_ml.pitch.keypoints import run_pitch_keypoints

                if load_keypoints_config().run is None:
                    typer.echo("configs/keypoints.yaml has no `run`: no pitch keypoints")
                    continue
                run_pitch_keypoints(
                    match, start_s=start, duration_s=duration, force=force, log=typer.echo
                )
            elif name == "camera-fit":
                from saha_ml.pitch.fit import run_camera_fit

                run_camera_fit(match, log=typer.echo)
            elif name == "positions":
                from saha_ml.pitch.positions import run_positions

                run_positions(match, log=typer.echo)
            elif name == "teams":
                from saha_ml.team.assign import run_teams

                run_teams(match, log=typer.echo)
            elif name == "appearance":
                from saha_ml.identity.config import load_identity_config
                from saha_ml.identity.crops import load_crops, run_crops
                from saha_ml.identity.embed import embed_match

                cfg = load_identity_config()
                if force or load_crops(match) is None:
                    run_crops(match, config=cfg, log=typer.echo)
                embed_match(match, cfg.embedder, cfg, log=typer.echo)
            elif name == "numbers":
                from saha_ml.numbers.read import run_numbers

                run_numbers(match, log=typer.echo)
            elif name == "identity":
                from saha_ml.identity.group import run_identity

                run_identity(match, log=typer.echo)
            elif name == "events":
                from saha_ml.events.run import run_events

                run_events(match, log=typer.echo)
            elif name == "stats":
                from saha_ml.stats.run import run_stats

                run_stats(match, log=typer.echo)
    except (IngestError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    if {"track", "positions", "teams", "identity"} & set(chosen):
        _record_progress()


@render_app.command("tracks")
def render_tracks_cmd(
    match: Annotated[str, typer.Argument(help="Match id")],
    start: Annotated[float | None, typer.Option("--start", help="From this second")] = None,
    duration: Annotated[float | None, typer.Option("--duration", help="Seconds to render")] = None,
) -> None:
    """Review video of detection and tracking (data/matches/<id>/review/tracks*.mp4)."""
    from saha_ml.media import MediaError
    from saha_ml.render.tracks import render_tracks

    try:
        render_tracks(match, start_s=start, duration_s=duration, log=typer.echo)
    except (MediaError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@render_app.command("identities")
def render_identities_cmd(
    match: Annotated[str, typer.Argument(help="Match id")],
    start: Annotated[float, typer.Option("--start", help="From this second")],
    duration: Annotated[float, typer.Option("--duration", help="Seconds to render")] = 60.0,
) -> None:
    """Review video of who is who as a new match gets it (names from the other matches, before
    fixing; checked against the captain's saves where there are some):
    data/matches/<id>/review/identities_<start>s.mp4, never in git."""
    from saha_ml.media import MediaError
    from saha_ml.render.identities import KINDS, render_identities

    try:
        _, tally = render_identities(match, start_s=start, duration_s=duration, log=typer.echo)
    except (MediaError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    n = sum(tally.values())
    if n:
        typer.echo(
            "our players' boxes: "
            + ", ".join(f"{k} {100 * tally[k] / n:.1f}%" for k in KINDS)
            + f" ({n} boxes)"
        )


@render_app.command("minimap")
def render_minimap_cmd(
    match: Annotated[str, typer.Argument(help="Match id")],
    start: Annotated[float | None, typer.Option("--start", help="From this second")] = None,
    duration: Annotated[float | None, typer.Option("--duration", help="Seconds to render")] = None,
) -> None:
    """Review video of pitch registration: the fitted pitch lines on the video, and the pitch
    from above with the people on the turf and the ball (data/matches/<id>/review/minimap*.mp4)."""
    from saha_ml.media import MediaError
    from saha_ml.render.minimap import render_minimap

    try:
        render_minimap(match, start_s=start, duration_s=duration, log=typer.echo)
    except (MediaError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@render_app.command("events")
def render_events_cmd(
    match: Annotated[str, typer.Argument(help="Match id")],
    start: Annotated[float | None, typer.Option("--start", help="From this second")] = None,
    duration: Annotated[float | None, typer.Option("--duration", help="Seconds to render")] = None,
) -> None:
    """The events stage's view beside the footage: people, the ball, touches and passes, on the
    video and from above, coloured against the captain's labels where checked (right, extra,
    wrong player, missed). Without a range, the checked minutes
    (data/matches/<id>/review/events_*.mp4; never in git: names)."""
    from saha_ml.media import MediaError
    from saha_ml.render.events import render_events

    try:
        render_events(match, start_s=start, duration_s=duration, log=typer.echo)
    except (MediaError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@render_app.command("coverage")
def render_coverage(
    match: Annotated[str, typer.Argument(help="Match id")],
) -> None:
    """Colour-coded review video of the coverage pass (data/matches/<id>/review/coverage.mp4)."""
    from saha_ml.ingest.pipeline import IngestError
    from saha_ml.media import MediaError
    from saha_ml.render.coverage import render_coverage as render

    try:
        render(match, log=typer.echo)
    except (IngestError, MediaError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def review(
    what: Annotated[
        str,
        typer.Argument(
            help="What to review: identities, teach, clips, check, players, events, passes or names"
        ),
    ],
    match: Annotated[
        str | None,
        typer.Argument(help="Match id (identities, events, passes, names; check: only this match)"),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(
            "--port",
            help="Port on localhost (8765; teach 8766; clips 8767; check 8768; players 8770; "
            "events 8771; passes 8772; names 8773)",
        ),
    ] = None,
    no_open: Annotated[bool, typer.Option("--no-open", help="Don't open the browser")] = False,
    player: Annotated[
        list[str] | None,
        typer.Option("--player", help="teach: ask about these players (repeat), not the weakest"),
    ] = None,
    all_players: Annotated[
        bool, typer.Option("--all", help="teach: ask about every player of the roster")
    ] = False,
) -> None:
    """Open a local review tool on localhost. identities <match>: check and fix who is who in a
    match (name our players, move pieces, merge groups); Save writes labels/identities.json.
    teach: yes/no questions about pieces of unchecked matches that may be each of our players
    (the weakest in the latest `saha identity players` report, each --player, or --all); each
    answer is saved at once to that match's labels/teach.json. Crops in each player's strip of
    examples can be removed too (someone else). clips: name the people followed through
    `saha identity clips` (every change saved to labels/clips.json; a match marked done teaches,
    a test match only scores). check: the saved names on the checked matches that are likely
    wrong (the same name on two people at the same moment, or a piece that clearly looks like
    another player), each fixed in one click (labels/identities.json, labels/check.json).
    players: every photo of each of our players on every match (training, golden, test), least
    like them first; single photos moved where their label lives. events <match>: the events
    stage's touches in a few fixed minutes of the match, checked against the video (every change
    saved to labels/events.json, the answer key of `saha events eval`). passes <match>: the
    passes alone in the same minutes (from the touch check where there is one, else the stage's),
    each with where it went (labels/passes.json, which `saha events eval` then scores passes on).
    names <match>: who played, and our team's rows without a name, each named in a click among
    the players it looks most like (labels/names.json; the events stage and the gallery use it)."""
    if what == "names" and match:
        from saha_ml.review.names import serve as names

        try:
            names(match, port=port or 8773, open_browser=not no_open, log=typer.echo)
        except RuntimeError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        return
    if what in ("events", "passes") and match:
        from saha_ml.review.events import serve as events

        try:
            events(match, port=port or (8772 if what == "passes" else 8771),
                   open_browser=not no_open, log=typer.echo, passes=what == "passes")  # fmt: skip
        except RuntimeError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        return
    if what == "players":
        from saha_ml.review.players import serve as players

        players(port=port or 8770, open_browser=not no_open, log=typer.echo)
        return
    if what == "check":
        from saha_ml.review.check import serve as check

        try:
            check([match] if match else None, port=port or 8768, open_browser=not no_open,
                  log=typer.echo)  # fmt: skip
        except RuntimeError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        return
    if what == "clips":
        from saha_ml.review.clips import serve as clips

        try:
            clips(port=port or 8767, open_browser=not no_open, log=typer.echo)
        except RuntimeError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        return
    if what == "teach":
        from saha_ml.identity.roster import load_roster
        from saha_ml.identity.teach import serve as teach

        if all_players:
            player = [p["name"] for p in load_roster()]
        teach(port=port or 8766, open_browser=not no_open, log=typer.echo, players=player)
        return
    if what != "identities" or not match:
        typer.echo("error: try `saha review identities <match>` or `saha review teach`", err=True)
        raise typer.Exit(1)
    from saha_ml.review.identities import serve

    try:
        serve(match, port=port or 8765, open_browser=not no_open, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def publish(
    matches: Annotated[list[str], typer.Argument(help="Match ids")],
    url: Annotated[str | None, typer.Option(help="The site (default: publish.yaml)")] = None,
    dry_run: Annotated[bool, typer.Option(help="Build and check the files, send nothing")] = False,
) -> None:
    """Turn processed matches into the data contract's files and send them to the website
    (configs/publish.yaml): roster, match, events, stats and positions, checked first. The
    events and stats stages must have run. Files in data/matches/<id>/publish/ (never in git)."""
    from saha_ml.publish.build import build, push

    failed = False
    for k, match in enumerate(matches):
        try:
            built = build(match, log=typer.echo)
        except (RuntimeError, FileNotFoundError) as exc:
            typer.echo(f"error: {match}: {exc}", err=True)
            failed = True
            continue
        if built.errors:
            typer.echo(f"error: {match}: {len(built.errors)} problems, not sent", err=True)
            failed = True
            continue
        if dry_run:
            continue
        try:
            result = push(match, url=url, roster=k == 0)
        except RuntimeError as exc:
            typer.echo(f"error: {match}: {exc}", err=True)
            raise typer.Exit(1) from exc
        m = result.get("match") or {}
        typer.echo(f"{match}: {m.get('status')} (version {m.get('version')}) on the site")
    if failed:
        raise typer.Exit(1)


@app.command()
def train(model: Annotated[str, typer.Argument(help="Which model, e.g. detector")]) -> None:
    """Train a model in Colab (Phase M2+)."""
    _not_yet("train", "M2")


@app.command("eval")
def eval_(match: Annotated[str, typer.Argument(help="Golden match id")]) -> None:
    """Score the pipeline on a golden match's labels: detection, and the people and ball the
    track stage keeps (data/reports/eval/<match>_<time>/; configs/golden.yaml, `eval`)."""
    from saha_ml.evaluation.golden import run_eval

    try:
        run_eval(match, log=typer.echo)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@detect_app.command("bakeoff")
def detect_bakeoff(
    only: Annotated[
        list[str] | None,
        typer.Option("--only", help="Run only this candidate (repeatable); default: all."),
    ] = None,
) -> None:
    """Score detectors, pretrained and fine-tuned, on the labeled test frames
    (configs/detect.yaml, `bakeoff`)."""
    from saha_ml.detect.bakeoff import run_bakeoff

    run_bakeoff(only, log=typer.echo)
    _record_progress()


@detect_app.command("train")
def detect_train(
    run: Annotated[str, typer.Argument(help="A run in configs/detect.yaml (train.runs)")],
    tag: Annotated[str, typer.Option("--tag", help="Version tag for the output folder")] = "v1",
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Override the epochs (quick checks)")
    ] = None,
    input_size: Annotated[
        int | None, typer.Option("--input", help="Override the input size (quick checks)")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Use only this many frames (quick checks)")
    ] = None,
) -> None:
    """Fine-tune a detector on the labeled datasets in configs/detect.yaml (`train`); the
    weights go to models/<run>/<date>_<tag>/. Needs `uv sync --group train`."""
    from saha_ml.detect.train import train

    try:
        train(run, tag=tag, epochs=epochs, input_size=input_size, limit=limit, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@detect_app.command("drop-outside")
def detect_drop_outside(
    dataset: Annotated[Path, typer.Argument(help="Pre-filled dataset already pushed to CVAT")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Only count the boxes it would delete")
    ] = False,
) -> None:
    """Delete pre-filled boxes outside the boards from a CVAT task (`drop_outside` in
    configs/detect.yaml). Boxes the captain has changed are never touched."""
    from saha_ml.detect.prefill import drop_outside

    try:
        drop_outside(dataset, dry_run=dry_run, log=typer.echo)
    except Exception as exc:  # network and API errors from the SDK
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@detect_app.command("prefill")
def detect_prefill(
    dataset: Annotated[
        Path, typer.Argument(help="Dataset (its name, or its folder) from `saha sample-frames`")
    ],
    allow_golden: Annotated[
        bool,
        typer.Option(
            "--allow-golden",
            help="Pre-fill golden-match frames too (recorded; see docs/evaluation.md)",
        ),
    ] = False,
) -> None:
    """Pre-fill a dataset's boxes with a detector (configs/detect.yaml, `prefill`), to correct
    in CVAT after `saha cvat push --prefill`."""
    from saha_ml.detect.prefill import prefill
    from saha_ml.paths import dataset_dir

    try:
        prefill(dataset_dir(dataset), allow_golden=allow_golden, log=typer.echo)
    except (RuntimeError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@ball_app.command("sample-clips")
def ball_sample_clips(
    name: Annotated[str, typer.Option("--name", help="Dataset name, e.g. ball-trial")],
    fast: Annotated[
        int, typer.Option("--fast", help="Clips where the ball was lost in flight")
    ] = 0,
    crowded: Annotated[
        int, typer.Option("--crowded", help="Clips with the ball among players' feet")
    ] = 0,
    open_: Annotated[int, typer.Option("--open", help="Clips of ordinary play")] = 0,
    near: Annotated[
        int, typer.Option("--near", help="Clips with the ball close to the camera")
    ] = 0,
    foot: Annotated[
        int,
        typer.Option(
            "--foot",
            help="Clips where a ball model's dot was on a player's feet (`saha ball find-feet`)",
        ),
    ] = 0,
    air: Annotated[
        int,
        typer.Option("--air", help="Clips where the ball was seen in the air, then lost"),
    ] = 0,
    holdout: Annotated[
        int,
        typer.Option(
            "--holdout",
            help="Of those, set this many aside into <name>-holdout: labeled from scratch, "
            "never trained on",
        ),
    ] = 0,
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Only these matches (default: every tracked match)"),
    ] = None,
    purpose: Annotated[str, typer.Option("--purpose", help="What the clips are for")] = "",
) -> None:
    """Pick short clips of consecutive frames to label the ball on (configs/ball.yaml); saves
    every frame to data/datasets/<date>_<name>/."""
    from saha_ml.ball.clips import sample_clips
    from saha_ml.ingest.pipeline import IngestError

    try:
        sample_clips(
            name,
            {
                "fast": fast,
                "crowded": crowded,
                "open": open_,
                "near": near,
                "foot": foot,
                "air": air,
            },
            holdout=holdout,
            matches=match,
            purpose=purpose,
            log=typer.echo,
        )
    except (IngestError, RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@ball_app.command("find-feet")
def ball_find_feet(
    model: Annotated[str, typer.Argument(help="Trained ball model: <run> or <run>/<folder>")],
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Only these matches (default: every tracked match)"),
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="cuda, mps or cpu (default: the config's)")
    ] = None,
) -> None:
    """Find where a ball model puts its dot on a player's feet while the detector saw the
    ball elsewhere (configs/ball.yaml, `foot_*`), for `saha ball sample-clips --foot N`.
    Golden and test matches are skipped."""
    from saha_ml.ball.feet import find_feet
    from saha_ml.ingest.pipeline import IngestError
    from saha_ml.ingest.sampler import golden_matches, test_matches
    from saha_ml.paths import data_dir

    if match is None:
        root = data_dir() / "matches"
        skip = set(golden_matches()) | set(test_matches())
        match = sorted(
            p.name
            for p in root.glob("*")
            if (p / "track" / "ball.parquet").exists() and p.name not in skip
        )
    try:
        for m in match:
            find_feet(m, model, device=device, log=typer.echo)
    except (IngestError, RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@ball_app.command("prefill")
def ball_prefill(
    dataset: Annotated[Path, typer.Argument(help="Dataset folder from `saha ball sample-clips`")],
    allow_holdout: Annotated[
        bool,
        typer.Option(
            "--allow-holdout",
            help="Pre-fill held-out clips too (recorded; `saha ball eval` reports it)",
        ),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Also a trained ball model's dots where the path has none or a fill: "
            "<run> or <run>/<folder>, at its own threshold",
        ),
    ] = None,
    model_on_holdout: Annotated[
        bool,
        typer.Option(
            "--model-on-holdout",
            help="With --allow-holdout, the model's dots on held-out clips too: only a model "
            "not being judged on them (recorded; `saha ball eval` notes it)",
        ),
    ] = False,
    device: Annotated[
        str | None, typer.Option("--device", help="cuda, mps or cpu (default: the config's)")
    ] = None,
) -> None:
    """Pre-fill the ball on every frame of the clips from the ball path (and a ball model's
    dots with --model), for the captain to correct in CVAT (`saha cvat push <dataset>
    --prefill`). Held-out clips are refused unless --allow-holdout."""
    from saha_ml.ball.clips import prefill

    try:
        prefill(
            dataset,
            allow_holdout=allow_holdout,
            model=model,
            model_on_holdout=model_on_holdout,
            device=device,
            log=typer.echo,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@ball_app.command("train")
def ball_train(
    run: Annotated[str, typer.Argument(help="A run in configs/ball.yaml (train.runs)")],
    tag: Annotated[str, typer.Option("--tag", help="Version tag for the output folder")] = "v1",
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Override the epochs (quick checks)")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Use only this many clips (quick checks)")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="cuda, mps or cpu (default: the config's)")
    ] = None,
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", help="Train on this dataset instead of the config's; repeatable"),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Continue a stopped run, <run>/<folder>: with last.pt it goes on in that folder "
            "after its last epoch; with only best.pt, in a new --tag folder from those weights",
        ),
    ] = None,
    from_epoch: Annotated[
        int | None,
        typer.Option(
            "--from-epoch",
            help="With --resume of a run that has only best.pt: the epoch to go on at "
            "(default: the one after best.pt's); with --start-from, required",
        ),
    ] = None,
    start_from: Annotated[
        str | None,
        typer.Option(
            "--start-from",
            help="Go on from a finished run's best.pt, <run>/<folder>, with today's datasets, "
            "in a new --tag folder at --from-epoch of the schedule; its validation clips stay "
            "validation",
        ),
    ] = None,
) -> None:
    """Train the multi-frame ball model on the labeled clips in configs/ball.yaml (`train`);
    the weights go to models/<run>/<date>_<tag>/. Runs in Colab (train_ball.ipynb)."""
    from saha_ml.ball.train import train

    try:
        train(
            run,
            tag=tag,
            epochs=epochs,
            limit=limit,
            device=device,
            datasets=dataset,
            resume=resume,
            from_epoch=from_epoch,
            start_from=start_from,
            log=typer.echo,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@ball_app.command("last-epoch")
def ball_last_epoch(
    ref: Annotated[str, typer.Argument(help="A finished training, <run>/<folder>")],
) -> None:
    """Take a finished run's last epoch (last.pt) as a model of its own, <folder>-last beside
    it, whatever it scored on validation (`saha ball eval --model` then scores it): for a run
    whose best.pt stayed the weights it started from."""
    from saha_ml.ball.train import take_last_epoch

    try:
        out = take_last_epoch(ref)
    except (RuntimeError, FileNotFoundError, FileExistsError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    import json

    info = json.loads((out / "train.json").read_text())
    v = info["valid"]
    typer.echo(
        f"{out}: epoch {info['best_epoch']}, validation F1 {v['f1']} (precision "
        f"{v['precision']}, recall {v['recall']}, at {info['threshold']})"
    )


@ball_app.command("eval")
def ball_eval(
    model: Annotated[
        list[str] | None,
        typer.Option("--model", help="A trained ball model: <run> or <run>/<folder>; repeatable"),
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="cuda, mps or cpu (default: the config's)")
    ] = None,
    on: Annotated[
        str,
        typer.Option(
            "--on",
            help="test: the held-out clips; validation: one --model's own validation clips, "
            "with its dots starting ball tracks and not (to choose the ball step's settings)",
        ),
    ] = "test",
) -> None:
    """Score the ball path, the detector's ball and trained ball models on the held-out clips
    (`eval.datasets` in configs/ball.yaml); report in data/reports/ball/."""
    from saha_ml.ball.evaluate import evaluate

    try:
        evaluate(model or [], on=on, device=device, log=typer.echo)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    _record_progress()


@pitch_app.command("train")
def pitch_train(
    run: Annotated[str, typer.Argument(help="A run in configs/keypoints.yaml (train.runs)")],
    tag: Annotated[str, typer.Option("--tag", help="Version tag for the output folder")] = "v1",
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Override the epochs (quick checks)")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Use only this many frames (quick checks)")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="cuda, mps or cpu (default: the config's)")
    ] = None,
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", help="Train on this dataset instead of the config's; repeatable"),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Continue a stopped run, <run>/<folder>, after its last epoch (last.pt)",
        ),
    ] = None,
) -> None:
    """Train the pitch keypoint model on the labeled frames in configs/keypoints.yaml
    (`train`); the weights go to models/<run>/<date>_<tag>/. Runs in Colab
    (train_keypoints.ipynb)."""
    from saha_ml.pitch.train import train

    try:
        train(
            run,
            tag=tag,
            epochs=epochs,
            limit=limit,
            device=device,
            datasets=dataset,
            resume=resume,
            log=typer.echo,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@pitch_app.command("eval-fit")
def pitch_eval_fit(
    match: Annotated[str, typer.Argument(help="Match id with a camera fit")],
    dataset: Annotated[
        str | None,
        typer.Option(
            "--dataset",
            help="Labeled keypoint frames of the match to score on (default: the golden ones)",
        ),
    ] = None,
) -> None:
    """Score a match's camera fit on labeled keypoints: how far it puts them, in meters on the
    pitch and in pixels (data/reports/camera_fit/). A golden match's result goes to the accuracy
    history."""
    from saha_ml.pitch.fit_eval import run_fit_eval

    try:
        run_fit_eval(match, dataset=dataset, log=typer.echo)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@pitch_app.command("eval")
def pitch_eval(
    model: Annotated[
        str, typer.Argument(help="A trained keypoint model: <run>/<folder> under models/")
    ],
    match: Annotated[
        str | None, typer.Option("--match", help="One golden match (default: every one labeled)")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="cuda, mps or cpu (default: the fastest)")
    ] = None,
) -> None:
    """Score a keypoint model on the golden match's pitch keypoints (configs/golden.yaml,
    `eval.pitch`) at the threshold it chose in training; report in data/reports/pitch/."""
    from saha_ml.pitch.evaluate import run_pitch_eval

    try:
        run_pitch_eval(model, match_id=match, device=device, log=typer.echo)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@identity_app.command("bakeoff")
def identity_bakeoff_cmd(
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Training matches (default: identity.yaml's bakeoff)"),
    ] = None,
    only: Annotated[
        list[str] | None, typer.Option("--only", help="Only these embedders (identity.yaml)")
    ] = None,
) -> None:
    """Compare appearance embedders on the free check: crops of one piece are one person,
    pieces of one team seen together are two (configs/identity.yaml). Training matches only."""
    from saha_ml.identity.bakeoff import run_bakeoff

    try:
        run_bakeoff(matches=match, only=only, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@identity_app.command("check-grouping")
def identity_check_grouping_cmd(
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Training matches (default: identity.yaml's bakeoff)"),
    ] = None,
    embedder: Annotated[
        list[str] | None,
        typer.Option("--embedder", help="Embedders to group with (default: identity.yaml's)"),
    ] = None,
) -> None:
    """The free grouping check: long pieces split in two (are they rejoined?) and pairs seen
    together hidden (are two people joined?), with identity.yaml's grouping settings."""
    from saha_ml.identity.groupcheck import run_group_check

    try:
        run_group_check(matches=match, embedders=embedder, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@identity_app.command("train-head")
def identity_train_head_cmd(
    run: Annotated[str, typer.Argument(help="Run name, its folder under models/")],
    tag: Annotated[str, typer.Option("--tag", help="Folder tag: <date>_<tag>")] = "v1",
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Training matches (default: identity.yaml's bakeoff)"),
    ] = None,
) -> None:
    """Train a head on frozen appearance embeddings with the free labels (identity.yaml's
    head): leaving each match out in turn and scoring it there, then on all of them."""
    from saha_ml.identity.head import run_train_head

    try:
        run_train_head(run, tag=tag, matches=match, log=typer.echo)
    except (RuntimeError, FileExistsError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@numbers_app.command("train")
def numbers_train_cmd(
    run: Annotated[str, typer.Argument(help="Run name, its folder under models/")],
    tag: Annotated[str, typer.Option("--tag", help="Folder tag: <date>_<tag>")] = "v1",
    match: Annotated[
        list[str] | None,
        typer.Option(
            "--match", help="Training matches (default: identity.yaml's bakeoff, with saved names)"
        ),
    ] = None,
) -> None:
    """Teach the shirt-number reader our shirts with the captain's names and the roster
    (numbers.yaml's tune): leaving each match out in turn and checking it there, then on all of
    them. Training matches only, never golden."""
    from saha_ml.numbers.tune import run_train

    try:
        run_train(run, tag=tag, matches=match, log=typer.echo)
    except (RuntimeError, FileExistsError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@events_app.command("eval")
def events_eval(match: Annotated[str, typer.Argument(help="Match id")]) -> None:
    """The events stage against the captain's touches (`saha review events`, the minutes marked
    done): touches, passes and shots found (precision, recall), team, player and pass outcome
    right, possession; report in data/reports/events/, results in the accuracy history."""
    from saha_ml.events.evaluate import run_eval

    try:
        run_eval(match, log=typer.echo)
    except (RuntimeError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@events_app.command("learn")
def events_learn(
    dev_only: Annotated[
        bool, typer.Option("--dev-only", help="Development matches only: golden not scored")
    ] = False,
) -> None:
    """Option A: passes and passers learned from the captain's labels (`learn` in
    configs/events.yaml) instead of the rules' bars and "the nearest player": trained on the
    development matches' checked minutes (each minute left out in turn to check), then scored
    once on golden against the rules; report in data/reports/events/, into the history."""
    from saha_ml.events.learn import run_learn

    try:
        run_learn(golden=not dev_only, log=typer.echo)
    except (RuntimeError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@identity_app.command("players")
def identity_players_cmd(
    match: Annotated[
        list[str] | None,
        typer.Option("--match", help="Matches (default: every match with saved identities)"),
    ] = None,
) -> None:
    """How well each of our players is identified, against the captain's saved identities: named
    right, offered, named wrong, blank, right when named, rows, number reads, who they're
    mistaken for. Each match named from the others only. Report in data/reports/identity/."""
    from saha_ml.identity.players import run_players

    try:
        run_players(match, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@identity_app.command("eval")
def identity_eval_cmd(
    match: Annotated[str, typer.Argument(help="Match id with saved identities")],
) -> None:
    """Score the identity stage on the captain's saved identities (labels/identities.json):
    identity accuracy, group purity, person completeness, our players named right."""
    from saha_ml.identity.evaluate import run_eval

    try:
        run_eval(match, log=typer.echo)
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
