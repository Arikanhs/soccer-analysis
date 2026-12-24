"""The teams stage (Phase M4): kits from shirt colours per track piece, a piece cut where the
tracker swapped two players of different teams, halftime from the teams' sides, keepers by the
goal they defend, and the referee."""

from __future__ import annotations

import numpy as np

from saha_ml.team import assign as ta
from saha_ml.team.colours import cielab, overlap_shares, region_colour, rgb
from saha_ml.team.config import Region, TeamsConfig, TurfHsv

CFG = TeamsConfig(
    every_n_frames=1,
    max_overlap=0.1,
    min_height_to_width=1.4,
    shirt=Region(x0=0.3, x1=0.7, y0=0.18, y1=0.45),
    shorts=Region(x0=0.3, x1=0.7, y0=0.52, y1=0.68),
    turf=TurfHsv(hue=(35, 85), min_saturation=50, min_value=40),
    min_pixels=6,
    sample_pixels=8,
    palette_colours=8,
    min_boxes=5,
    kit_groups=5,
    shorts_weight=0.5,
    cut_window=5,
    cut_min_samples=10,
    cut_min_llr=0.3,
    role_cut_window_s=0.5,
    role_cut_min_s=2.0,
    team_min_delta_e=30,
    referee_max_at_once=1.15,
    referee_max_from_halfway_m=12,
    referee_min_votes=0.5,
    referee_max_speed_mps=1.2,
    referee_min_delta_e=30,
    gk_min_votes=0.5,
    gk_max_from_goal_m=10,
    side_window_s=1.0,
    side_min_boxes=5,
    halftime_search=(0.3, 0.7),
)
WHITE, BLACK, ORANGE, GREEN, GREY = (80, 0, 0), (10, 0, 0), (60, 45, 60), (60, -50, 30), (45, 2, -2)
FPS, N, LENGTH = 10.0, 400, 56.0  # 40 s, halftime at frame 200


def _match() -> dict[str, np.ndarray]:
    """Six white players (tracks 1-6), six black (7-12), an orange referee (13), a green keeper
    at x = 1 (14) and a grey one at x = 55 (15). White plays at x ~ 20 before halftime and ~ 36
    after; black the other way round. The tracker swapped track 3 onto a black player at frame
    240 without a jump."""
    rng = np.random.default_rng(0)
    rows: dict[str, list] = {
        k: [] for k in ("frame", "track", "role", "x", "speed", "shirt", "shorts")
    }
    for f in range(N):
        first = f < N // 2
        for t in range(1, 16):
            if t <= 6:
                shirt, x = WHITE, (20 if first else 36)
            elif t <= 12:
                shirt, x = BLACK, (36 if first else 20)
            elif t == 13:
                shirt, x = ORANGE, 28
            else:
                shirt, x = (GREEN, 1) if t == 14 else (GREY, 55)
            if t == 3 and f >= 240:
                shirt, x = BLACK, 20
            role = "referee" if t == 13 else "goalkeeper" if t >= 14 else "player"
            rows["frame"].append(f)
            rows["track"].append(t)
            rows["role"].append(role)
            rows["x"].append(x + rng.normal(0, 3))
            rows["speed"].append(0.5 if t >= 13 else 1.5)
            rows["shirt"].append(shirt)
            rows["shorts"].append(BLACK)
    out = {k: np.asarray(v) for k, v in rows.items()}
    n = len(out["frame"])
    out["role"] = out["role"].astype(object)
    out["piece"] = np.zeros(n, int)
    out["kept"] = np.ones(n, bool)
    noise = rng.normal(0, 2, (n, 2, CFG.sample_pixels, 3))
    out["pixels"] = (
        np.stack([out["shirt"], out["shorts"]], 1)[:, :, None, :].astype(float) + noise
    ).astype(np.float32)
    out["shirt"] = out["shirt"].astype(float) + rng.normal(0, 2, (n, 3))
    out["shorts"] = out["shorts"].astype(float) + rng.normal(0, 2, (n, 3))
    return out


def _run(m: dict[str, np.ndarray]):
    rows = np.arange(len(m["frame"]))
    return ta.assign(
        m["frame"], m["track"], m["piece"], m["role"], m["x"], m["speed"], m["kept"], rows,
        m["shirt"], m["shorts"], m["pixels"], LENGTH, FPS, CFG,
    )  # fmt: skip


def _team(cols: dict[str, np.ndarray], track: int, piece: int = 0) -> str | None:
    s = (cols["track_id"] == track) & (cols["piece"] == piece)
    assert s.sum() == 1
    return cols["team"][s][0]


def test_two_kits_make_two_teams_and_the_orange_kit_the_referee() -> None:
    _, cols, report = _run(_match())
    white = {_team(cols, t) for t in (1, 2, 4, 5, 6)}
    black = {_team(cols, t) for t in range(7, 13)}
    assert len(white) == 1 and len(black) == 1 and white != black
    assert white | black == {"A", "B"}
    assert _team(cols, 13) == "referee"
    assert cols["role"][cols["track_id"] == 13][0] == "referee"
    assert report["kits_found"] == "ok"


def test_a_piece_is_cut_where_the_tracker_swapped_onto_the_other_team() -> None:
    new_piece, cols, report = _run(_match())
    m = _match()
    three = m["track"] == 3
    assert set(new_piece[three & (m["frame"] < 235)]) == {0}
    assert set(new_piece[three & (m["frame"] >= 245)]) == {1}
    assert _team(cols, 3, 0) == _team(cols, 1)
    assert _team(cols, 3, 1) == _team(cols, 7)
    assert report["kit_cuts"] == 1
    # nobody else is cut
    assert set(new_piece[~three]) == {0}


def test_halftime_is_found_and_keepers_play_for_the_goal_they_defend() -> None:
    _, cols, report = _run(_match())
    assert abs(report["sides"]["halftime_frame"] - N // 2) <= FPS * CFG.side_window_s
    white, black = _team(cols, 1), _team(cols, 7)
    # before halftime white plays nearer x = 0, so the keeper at x = 1 is theirs
    assert _team(cols, 14) == white and _team(cols, 15) == black
    keepers = cols["role"] == "goalkeeper"
    assert set(cols["track_id"][keepers]) == {14, 15}
    assert set(cols["team_by"][keepers]) == {"side"}


def test_a_lone_slow_kit_at_a_goal_is_not_the_referee() -> None:
    # a keeper-coloured kit, alone and slow, but at a goal
    stats = [
        {"kit": 0, "boxes": 900, "at_once": 4.0, "referee_votes": 0.0, "speed_mps": 1.5,
         "from_halfway_m": 10.0, "shirt": [80, 0, 0]},
        {"kit": 1, "boxes": 800, "at_once": 4.0, "referee_votes": 0.0, "speed_mps": 1.5,
         "from_halfway_m": 10.0, "shirt": [10, 0, 0]},
        {"kit": 2, "boxes": 100, "at_once": 1.0, "referee_votes": 0.0, "speed_mps": 0.6,
         "from_halfway_m": 26.0, "shirt": [60, -50, 30]},
        {"kit": 3, "boxes": 100, "at_once": 1.0, "referee_votes": 0.0, "speed_mps": 0.6,
         "from_halfway_m": 4.0, "shirt": [75, -5, 70]},
        {"kit": 4, "boxes": 300, "at_once": 2.0, "referee_votes": 0.0, "speed_mps": 1.5,
         "from_halfway_m": 10.0, "shirt": [60, 0, 0]},
    ]  # fmt: skip
    names, how = ta.name_kits(stats, CFG)
    assert how == "ok"
    assert names[0] == "A" and names[1] == "B"
    assert names[2] != "referee"  # the keeper's kit goes to a team (keepers are placed by side)
    assert names[3] == "referee"  # a yellow kit, alone, slow, in the middle: an unseen referee
    assert names[4] == "A"  # a white shirt in the shade: nearer white


def test_kit_cuts_ignore_short_flickers() -> None:
    frames = np.arange(60) * 6
    inv = np.zeros(60, int)
    label = np.zeros(60, int)
    label[[10, 11, 12, 30, 31, 32, 33]] = 1  # a few boxes look like the other team
    label[40:45] = -1  # unsure
    assert ta.kit_cuts(inv, frames, label, CFG) == []
    label[30:34] = 0
    label[35:] = 1  # from box 35 on: another team for 25 boxes
    cuts = ta.kit_cuts(inv, frames, label, CFG)
    assert len(cuts) == 1
    piece, start = cuts[0]
    assert piece == 0 and frames[34] < start <= frames[35]


def test_refined_pieces_are_numbered_in_time_order_within_a_track() -> None:
    track = np.array([5, 5, 5, 5, 5, 5, 9, 9])
    piece = np.array([0, 0, 0, 1, 1, 1, 0, 0])
    frame = np.array([0, 10, 20, 30, 40, 50, 0, 10])
    out = ta.refine_pieces(track, piece, frame, {(5, 0): [15], (5, 1): [45]})
    assert out.tolist() == [0, 0, 1, 2, 2, 3, 0, 0]


def test_weighted_kmeans_finds_two_blobs() -> None:
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(0, 1, (50, 3)), rng.normal(20, 1, (50, 3))])
    labels, centres = ta.weighted_kmeans(x, np.ones(100), 2)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:])) == 1 and labels[0] != labels[-1]
    assert sorted(np.round(centres[:, 0] / 20).tolist()) == [0, 1]


def test_box_colour_skips_the_turf_and_overlaps_count() -> None:
    import cv2

    img = np.zeros((100, 60, 3), np.uint8)
    img[:] = (40, 160, 40)  # turf (BGR)
    img[20:45, 20:40] = (30, 30, 200)  # a red shirt over part of the shirt region
    lab8 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = region_colour(lab8, hsv, np.array([0.0, 0.0, 60.0, 100.0]), CFG.shirt, CFG)
    assert out is not None
    median, pixels = out
    red = rgb(cielab(median))
    assert red[0] > 150 and red[1] < 80 and red[2] < 80
    assert len(pixels) == CFG.sample_pixels
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], float)
    assert np.allclose(overlap_shares(boxes), [0.5, 0.5, 0.0])


def test_a_piece_is_cut_where_the_detector_stops_calling_it_the_keeper() -> None:
    fps = 30.0
    frames = np.arange(240)
    inv = np.zeros(240, int)
    role = np.array(["goalkeeper"] * 240, object)
    role[100:140] = "player"  # 1.3 s: the keeper seen from behind
    assert ta.role_cuts(inv, frames, role, fps, CFG) == []
    role[150:] = "player"  # from frame 150 on, someone else: a teammate near the goal
    cuts = ta.role_cuts(inv, frames, role, fps, CFG)
    assert len(cuts) == 1 and 95 <= cuts[0][1] <= 155


def test_a_role_flicker_in_the_same_shirt_is_not_cut_but_a_swap_is() -> None:
    m = _match()
    rng = np.random.default_rng(2)
    flicker = (m["track"] == 14) & (m["frame"] >= 100) & (m["frame"] < 140)
    m["role"][flicker] = "player"  # 4 s: the detector calls the green keeper a player
    swap = (m["track"] == 13) & (m["frame"] >= 300)  # the referee's track goes onto a black player
    m["role"][swap] = "player"
    m["x"][swap] = 20 + rng.normal(0, 3, swap.sum())
    m["shirt"][swap] = np.asarray(BLACK, float) + rng.normal(0, 2, (swap.sum(), 3))
    m["pixels"][swap, 0] = np.asarray(BLACK, np.float32) + rng.normal(
        0, 2, (swap.sum(), CFG.sample_pixels, 3)
    ).astype(np.float32)
    new_piece, cols, report = _run(m)
    assert report["role_cuts_found"] >= 3
    assert set(new_piece[m["track"] == 14]) == {0}
    assert cols["role"][cols["track_id"] == 14][0] == "goalkeeper"
    thirteen = m["track"] == 13
    assert set(new_piece[thirteen & (m["frame"] < 295)]) == {0}
    assert set(new_piece[thirteen & (m["frame"] >= 305)]) == {1}
    assert _team(cols, 13, 0) == "referee" and _team(cols, 13, 1) == _team(cols, 7)


def test_the_captains_labels_are_scored_per_box_whatever_the_letters() -> None:
    from saha_ml.team.check import check_labels

    frame = np.array([0, 0, 0, 6, 6, 6])
    track = np.array([1, 2, 3, 1, 2, 3])
    team = ["B", "A", "referee", "B", "B", None]  # this run's letters: ours is B
    role = ["player", "player", "referee", "goalkeeper", "player", None]
    shown = "shown to the captain, not flagged"
    labels = {
        "said_on": "2026-12-23",
        "boxes": [
            {"crop": 1, "frame": 0, "track_id": 1, "team": "ours", "keeper": None, "source": shown},
            {"crop": 2, "frame": 6, "track_id": 2, "team": "ours", "keeper": None, "source": shown},
            {"crop": 3, "frame": 0, "track_id": 2, "team": "theirs", "keeper": None,
             "source": "captain"},
            {"crop": 4, "frame": 6, "track_id": 1, "team": "ours", "keeper": False,
             "source": "captain"},
            {"crop": 5, "frame": 0, "track_id": 3, "team": None, "keeper": None,
             "not_referee": True, "source": "captain"},
            {"crop": 6, "frame": 99, "track_id": 9, "team": "ours", "keeper": None,
             "source": shown},
        ],
    }  # fmt: skip
    out = check_labels(labels, frame, track, team, role)
    assert out["our_letter"] == "B" and out["boxes"] == 5 and out["boxes_missing"] == 1
    assert out["measures"]["team_shown"] == {"right": 2, "total": 2}
    assert out["measures"]["team_flagged"] == {"right": 2, "total": 2}
    assert out["measures"]["keeper_flagged"] == {"right": 0, "total": 1}
    assert out["measures"]["not_referee_flagged"] == {"right": 0, "total": 1}
    assert out["team_right_share"] == 1.0 and out["keeper_right_share"] == 0.0
    assert {w["crop"] for w in out["wrong"]} == {4, 5}


def test_our_team_is_the_usual_kit_where_the_captain_has_not_said(monkeypatch, tmp_path) -> None:
    import json

    from saha_ml.team import check
    from saha_ml.team.config import load_teams_config

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    folder = tmp_path / "matches" / "m" / "teams"
    folder.mkdir(parents=True)
    kits = [{"team": "A", "shirt": [20, 2, 3], "boxes": 9},  # dark
            {"team": "B", "shirt": [72, 4, 2], "boxes": 9},  # white
            {"team": "referee", "shirt": [74, 5, 1], "boxes": 9}]  # fmt: skip
    (folder / "teams.json").write_text(json.dumps({"created_at": "t", "kits": kits}))
    usual = load_teams_config().our_usual_shirts_cielab
    assert usual  # the config guesses our white shirts
    assert check.our_letter("m") == "B"
    # the captain's word wins: they named the dark kit's shirts as ours
    (tmp_path / "matches" / "m" / "labels").mkdir()
    labels = {"our_team": {"kit_shirts_cielab": [[21, 2, 3]]}}
    check.labels_path("m").write_text(json.dumps(labels))
    assert check.our_letter("m") == "A"
