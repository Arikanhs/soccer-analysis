from __future__ import annotations

from typer.testing import CliRunner

from saha_ml.cli import app

runner = CliRunner()


def test_help_lists_the_pipeline_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("contract", "fixtures", "config", "ingest", "run-match", "publish", "eval"):
        assert command in result.output


def test_checks_pass_on_the_committed_files(fixture_dir) -> None:
    assert runner.invoke(app, ["config", "check"]).exit_code == 0
    assert runner.invoke(app, ["contract", "export", "--check"]).exit_code == 0
    result = runner.invoke(app, ["contract", "validate", str(fixture_dir)])
    assert result.exit_code == 0, result.output
    assert "OK" in result.output


def test_future_commands_say_when_they_arrive() -> None:
    result = runner.invoke(app, ["ingest", "https://www.youtube.com/watch?v=yTW5cxUMdMc"])
    assert result.exit_code == 2
    assert "Phase M1" in result.output
