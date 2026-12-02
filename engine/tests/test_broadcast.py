"""Broadcast mode: telling match play from warm-ups, practice, replays and close-ups.

The rules are checked on a scripted broadcast: a View (what the picture
shows over time) and the hits a microphone would hear, built by hand so each
rule has one stretch that should break it and nothing else.
"""

import numpy as np
import pytest

from padel_engine import broadcast, events
from padel_engine.audio import Hits
from padel_engine.broadcast import View
from padel_engine.config import BroadcastConfig, ClipsConfig, EngineConfig

FPS = 2.0


class _Feat:
    """Flat loudness: the rules never look at it."""

    def __init__(self, duration: float):
        self.times = np.arange(0.0, duration, 0.05)
        self.loudness_db = np.zeros(len(self.times))


def make_view(duration: float, scenes: list[tuple[float, float, bool, int, int]]) -> View:
    """Samples at 2 a second; each scene (start, end, main camera, near, far) sets them."""
    t = np.arange(0.0, duration, 1 / FPS)
    main = np.zeros(len(t), bool)
    near = np.zeros(len(t), int)
    far = np.zeros(len(t), int)
    for a, b, m, n, f in scenes:
        sel = (t >= a) & (t < b)
        main[sel] = m
        near[sel] = n if m else 0
        far[sel] = f if m else 0
    return View(times=t, main=main, on_court=near + far, near=near, far=far)


def rally(start: float, shots: int, every: float = 1.0) -> list[float]:
    return [start + i * every for i in range(shots)]


def scripted_broadcast():
    """Ten minutes of a broadcast, with the stretch each rule should catch."""
    hits: list[float] = []
    scenes = [(0, 600, True, 2, 2)]  # by default: the main camera, two a side
    # Warm-up, before the match: two players knocking up at a time (B2).
    hits += rally(10, 30, 0.8)
    scenes.append((5, 40, True, 1, 1))
    # Point 1.
    hits += rally(60, 12)
    # A replay of point 1 from another camera (B1).
    hits += rally(80, 12)
    scenes.append((78, 95, False, 0, 0))
    # Point 2, with a close-up cut in after its last shot: the cut is not play.
    hits += rally(110, 8)
    scenes.append((118.5, 130, False, 0, 0))
    hits += rally(119, 5)  # the crowd and the ball bounced in the close-up
    # Three players on one side collecting balls, still hitting (B3).
    hits += rally(150, 10)
    scenes.append((148, 162, True, 3, 1))
    # A warm-up with several balls at once: far too many hits (B4).
    hits += rally(200, 60, 0.3)
    # Point 3.
    hits += rally(260, 20, 1.1)
    # A long knock-up without a pause (B5).
    hits += rally(320, 140, 1.0)
    # Point 4: players at the net hide each other for a while, but it is a point.
    hits += rally(500, 16)
    scenes.append((505, 511, True, 1, 2))
    return np.array(sorted(hits)), make_view(600, scenes)


def find(hits: np.ndarray, view: View | None, rules: BroadcastConfig | None = None):
    h = Hits(times=hits, strength=np.ones(len(hits)))
    return events.find_rallies(h, _Feat(600), ClipsConfig(), view=view, rules=rules or BroadcastConfig())


def test_only_match_play_counts_as_a_point():
    hits, view = scripted_broadcast()
    rallies, timeline = find(hits, view)
    assert [round(r.start) for r in rallies] == [60, 110, 260, 500]
    assert [r.index for r in rallies] == [0, 1, 2, 3]  # numbered afresh: Point 1 is the first real point
    assert rallies[1].end < 118.5  # the close-up after point 2 is not part of it

    rules = {round(x.start): x.rule for x in timeline.left_out}
    assert rules == {10: "B2", 80: "B1", 119: "B1", 150: "B3", 200: "B4", 320: "B5"}
    assert all(x.reason for x in timeline.left_out)


def test_personal_mode_counts_every_rally_as_before():
    hits, _ = scripted_broadcast()
    rallies, timeline = find(hits, None)
    assert len(rallies) == 9  # the warm-up, replay, knock-ups and all
    assert timeline.left_out == []


def test_each_rule_has_its_own_setting():
    hits, view = scripted_broadcast()
    loose = BroadcastConfig(min_players_share=0.0, max_hits_per_s=10.0, max_point_s=1000.0)
    rallies, timeline = find(hits, view, loose)
    assert {x.rule for x in timeline.left_out} == {"B1"}
    assert [round(r.start) for r in rallies] == [10, 60, 110, 150, 200, 260, 320, 500]


def test_a_point_needs_the_main_camera_for_most_of_it():
    # Hits on the main camera either side of a short cut-away belong to one stretch; mostly off is a replay.
    view = make_view(100, [(0, 100, True, 2, 2), (12, 19, False, 0, 0)])
    hits = np.array(rally(10, 3) + rally(13, 3) + rally(19, 3))
    rallies, timeline = find(hits, view)
    assert rallies == [] and [x.rule for x in timeline.left_out] == ["B1"]


def test_view_main_at_uses_the_nearest_sample():
    view = make_view(10, [(0, 10, False, 0, 0), (4, 6, True, 2, 2)])
    assert view.main_at(np.array([3.0, 4.2, 5.6, 6.4, 9.0]), 0.3).tolist() == [False, True, True, False, False]


def test_main_camera_is_the_shot_the_broadcast_keeps_returning_to():
    rng = np.random.default_rng(0)
    wide = rng.uniform(0, 255, (36, 64, 3)).astype(np.float32)
    frames, truth = [], []
    for i in range(200):
        if i % 5 in (1, 2):  # close-ups and replays: each a different picture
            frames.append(rng.uniform(0, 255, (36, 64, 3)).astype(np.float32))
            truth.append(False)
        else:  # the wide shot with players moving: a little noise
            frames.append(wide + rng.normal(0, 2, wide.shape).astype(np.float32))
            truth.append(True)
    main, diff = broadcast.main_camera(np.stack(frames), BroadcastConfig())
    assert main.tolist() == truth
    assert diff[np.array(truth)].max() < diff[~np.array(truth)].min()


def test_net_row_splits_four_players_two_and_two():
    rng = np.random.default_rng(1)
    feet = []
    for _ in range(50):
        far = rng.uniform(100, 180, 2)
        near = rng.uniform(260, 500, 2)
        feet.append(np.concatenate([far, near]))
    feet += [np.array([120.0, 300.0])]  # frames without four people don't vote
    row = broadcast.net_row(feet)
    assert 180 < row < 260
    assert broadcast.net_row([np.array([1.0, 2.0])]) is None


def test_counting_people_on_the_floor_and_either_side_of_the_net():
    floor = np.zeros((100, 200), bool)
    floor[40:100, 20:180] = True
    feet = {
        0: np.array([[50, 50], [150, 55], [60, 90], [140, 95]], float),  # four on court
        1: np.array([[50, 50], [150, 55], [60, 90], [5, 95]], float),  # one by the side wall
        2: np.array([[100, 20], [60, 90]], float),  # a ball kid behind the glass and one player
    }
    view = broadcast.count_people(np.array([0.0, 0.5, 1.0, 1.5]), np.array([1, 1, 1, 0], bool), feet, floor,
                                  BroadcastConfig(floor_margin_px=2))
    assert view.on_court.tolist() == [4, 3, 1, 0]
    assert view.near.tolist() == [2, 1, 1, 0] and view.far.tolist() == [2, 2, 0, 0]


def test_view_csv_round_trip(tmp_path):
    _, view = scripted_broadcast()
    broadcast.write_view(tmp_path / "view.csv", view)
    back = broadcast.read_view(tmp_path / "view.csv")
    np.testing.assert_allclose(back.times, view.times, atol=1e-3)
    for k in ("main", "on_court", "near", "far"):
        assert getattr(back, k).tolist() == getattr(view, k).tolist()


def test_mode_defaults_and_validation():
    assert EngineConfig().mode == "personal"
    assert EngineConfig.model_validate({"mode": "broadcast"}).mode == "broadcast"
    with pytest.raises(ValueError):
        EngineConfig.model_validate({"mode": "tv"})
