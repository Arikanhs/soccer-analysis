"""`saha identity clips`: clip starts, the cautious tracker, the angle strip."""

from __future__ import annotations

import numpy as np

from saha_ml.identity.clips import clip_starts, link_tracks
from saha_ml.identity.config import load_identity_config
from saha_ml.review.clips import diverse


def _cfg():
    return load_identity_config().clips


def test_clip_starts_spread_and_inside_the_video():
    cfg = _cfg()
    starts = clip_starts(2700.0, cfg)
    assert len(starts) == len(cfg.at)
    assert starts == sorted(starts)
    assert all(0 <= s <= 2700 - cfg.duration_s for s in starts)
    assert clip_starts(20.0, cfg) == [0]  # a video shorter than a clip: one clip from the start


def _box(cx: float, cy: float, h: float = 100.0) -> list[float]:
    return [cx - h / 4, cy - h / 2, cx + h / 4, cy + h / 2]


def test_two_people_apart_are_two_whole_tracks():
    frames = [np.array([_box(100 + 8 * i, 300), _box(900 - 8 * i, 300)]) for i in range(20)]
    busy = [np.zeros(2, bool) for _ in frames]
    ids = link_tracks(frames, busy, _cfg())
    assert {int(x) for t in ids for x in t} == {0, 1}
    assert all(list(t) == list(ids[0]) for t in ids)  # each keeps its id all the way


def test_a_fast_runner_is_followed_by_where_he_was_heading():
    # 40 px a frame: more than the box is wide (50 px), so boxes don't overlap frame to frame
    frames = [np.array([_box(100 + 40 * i, 300)]) for i in range(10)]
    ids = link_tracks(frames, [np.zeros(1, bool)] * 10, _cfg())
    assert len({int(t[0]) for t in ids}) == 1


def test_overlapping_people_end_their_tracks():
    cfg = _cfg()
    frames, busy = [], []
    for i in range(12):
        a, b = _box(300 + 10 * i, 300), _box(420 - 10 * i, 300)
        frames.append(np.array([a, b]))
        crowd = abs(120 - 20 * i) < 40  # boxes 50 px wide: overlapping when centres are close
        busy.append(np.array([crowd, crowd]))
    ids = link_tracks(frames, busy, cfg)
    crowded = [i for i, b in enumerate(busy) if b.any()]
    assert all((ids[i] == -1).all() for i in crowded)  # never in a track while crowded
    before = {int(t) for t in ids[crowded[0] - 1]}
    after = {int(t) for t in ids[crowded[-1] + 1]}
    assert not before & after  # new tracks after: no guessing who is who


def test_two_candidates_alike_link_nobody():
    cfg = _cfg()
    # one track, then two boxes equally near where it was heading: it ends
    frames = [np.array([_box(500, 300)]), np.array([_box(490, 300), _box(510, 300)])]
    busy = [np.zeros(1, bool), np.zeros(2, bool)]
    ids = link_tracks(frames, busy, cfg)
    assert int(ids[0][0]) not in {int(t) for t in ids[1]}


def test_diverse_picks_unlike_crops_in_time_order():
    emb = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.98, 0.2], [-1, 0]], float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    rows = np.arange(5)
    picked = diverse(emb, rows, 3)
    assert picked == sorted(picked)
    assert {0, 2, 4} == set(picked)  # the front, the side and the back
    assert diverse(emb, rows[:2], 3) == [0, 1]


def _clip_match(tmp_path, monkeypatch, match: str) -> None:
    """A clips match with 3 tracks of 3 crops each in a throwaway data folder."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    (tmp_path / "roster.json").write_text(
        json.dumps({"players": [{"name": "Player A"}, {"name": "Player B"}]})
    )
    q = tmp_path / "matches" / match / "quick"
    q.mkdir(parents=True)
    n = 9
    pq.write_table(
        pa.table({
            "frame": pa.array([i * 12 for i in range(n)], pa.int32()),
            **{c: pa.array([0.0] * n, pa.float32()) for c in ("x1", "y1", "x2", "y2", "score")},
            "kind": pa.array(["player"] * n),
            "jpeg": pa.array([b""] * n, pa.binary()),
            "clip": pa.array([0] * n, pa.int16()),
            "track": pa.array([0, 0, 0, 1, 1, 1, 2, 2, 2], pa.int32()),
        }),
        q / "crops.parquet",
    )  # fmt: skip
    (q / "crops.json").write_text(
        json.dumps({"source": "clips", "fps": 30, "created_at": "2026-12-26T00:00:00+00:00"})
    )


def test_saving_a_done_clips_match_writes_its_quick_answers(tmp_path, monkeypatch):
    import json

    from saha_ml.review.clips import save

    match = "2099-01-01"
    _clip_match(tmp_path, monkeypatch, match)
    body = {
        "match": match,
        "tracks": {"0": "Player A", "1": "player b", "2": "not ours"},
        "prefill": {"0": "Player A", "1": "Player A"},
        "done": False,
    }
    save(match, body, log=lambda _: None)
    labels = json.loads((tmp_path / "matches" / match / "labels" / "clips.json").read_text())
    assert labels["tracks"] == {"0": "Player A", "1": "Player B", "2": "not ours"}
    quick = tmp_path / "matches" / match / "labels" / "quick.json"
    assert not quick.exists()  # not done: nothing teaches yet
    save(match, body | {"done": True}, log=lambda _: None)
    answers = json.loads(quick.read_text())["answers"]
    got = {(a["player"], a["answer"]): a["crops"] for a in answers}
    assert got == {
        ("Player A", "yes"): [0, 1, 2],
        ("Player B", "yes"): [3, 4, 5],
        ("Player A", "no"): [3, 4, 5],  # pre-named Player A, said to be Player B
    }
    save(match, body | {"done": True}, log=lambda _: None)  # saving again replaces, not adds
    assert len(json.loads(quick.read_text())["answers"]) == 3


def test_a_test_match_never_gets_quick_answers(tmp_path, monkeypatch):
    from saha_ml.review import clips as page

    match = "2099-01-02"
    _clip_match(tmp_path, monkeypatch, match)
    monkeypatch.setattr("saha_ml.ingest.sampler.test_matches", lambda: [match])
    page.save(
        match, {"match": match, "tracks": {"0": "Player A"}, "done": True}, log=lambda _: None
    )
    assert (tmp_path / "matches" / match / "labels" / "clips.json").exists()
    assert not (tmp_path / "matches" / match / "labels" / "quick.json").exists()
