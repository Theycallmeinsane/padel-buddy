"""Broadcast mode: what the picture says about when the match is being played.

A TV broadcast of a match (an FIP stream, say) is full of things that sound
like padel but are not points: the warm-up, players knocking up before the
first serve, replays and slow motion, close-ups between points, the crowd,
the tournament bumper. Counted from the sound alone they become extra
"rallies" and spoil the point count.

What a broadcast does give is one fixed main camera, high behind one back
wall, that shows the whole court whenever a point is played, with all four
players on it. So this module watches the picture a couple of times a
second and records:

- ``main``: whether the main wide camera is on. It is the shot the
  broadcast comes back to most, so it is found without any setting: the
  frames that look most alike, shrunk to a thumbnail, are the main camera;
  replays, close-ups and graphics look different.
- ``on_court``: how many people stand on the court floor (their feet on the
  floor's colour) while the main camera is on;
- ``near`` and ``far``: how many of those stand either side of the net. The
  net's row in the picture is learned from the players themselves: it is
  the row that most often splits four players two and two.

``events.apply_broadcast_rules`` then decides which rallies are match play.
Everything here except ``watch`` (which needs the video and a person
detector) is plain numpy, so the rules can be tested without a video.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import BroadcastConfig, DetectorConfig
from .video import batched, iter_frames, prefetch, probe, stride_for

ProgressFn = Callable[[float], None]

THUMB = (64, 36)  # thumbnail size (w, h) used to tell camera shots apart


@dataclass
class View:
    """The picture over time, sampled ``sample_fps`` times a second."""

    times: np.ndarray  # seconds
    main: np.ndarray  # bool: the main wide camera is on
    on_court: np.ndarray  # int: people on the court floor (0 when the main camera is off)
    near: np.ndarray  # int: of those, on the near side of the net
    far: np.ndarray  # int: of those, on the far side

    def __len__(self) -> int:
        return len(self.times)

    def span(self, a: float, b: float) -> slice:
        return slice(int(np.searchsorted(self.times, a, "left")), int(np.searchsorted(self.times, b, "right")))

    def main_at(self, t: np.ndarray, tolerance_s: float) -> np.ndarray:
        """For each time in ``t``: was the main camera on at the nearest sample (within ``tolerance_s``)?"""
        t = np.asarray(t, float)
        if not len(self.times) or not len(t):
            return np.zeros(len(t), bool)
        i = np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1) if len(self.times) > 1 else np.zeros(
            len(t), int
        )
        if len(self.times) > 1:
            left = i - 1
            i = np.where(np.abs(self.times[left] - t) <= np.abs(self.times[i] - t), left, i)
        return self.main[i] & (np.abs(self.times[i] - t) <= tolerance_s)


    def off_spans(self, min_s: float = 0.0) -> list[tuple[float, float]]:
        """Stretches (start, end) when the main camera is off: replays, close-ups, the crowd."""
        spans: list[tuple[float, float]] = []
        if not len(self.times):
            return spans
        step = float(np.median(np.diff(self.times))) if len(self.times) > 1 else 0.5
        off = ~self.main
        edges = np.flatnonzero(np.diff(np.concatenate([[0], off.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            start, end = float(self.times[a]) - step / 2, float(self.times[b - 1]) + step / 2
            if end - start >= min_s:
                spans.append((max(0.0, start), end))
        return spans


# -- the main camera ----------------------------------------------------------


def thumbnail(frame: np.ndarray) -> np.ndarray:
    """A tiny Lab picture of the frame: enough to tell one camera shot from another."""
    small = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)


def main_camera(thumbs: np.ndarray, cfg: BroadcastConfig) -> tuple[np.ndarray, np.ndarray]:
    """Which thumbnails show the main camera, and each one's difference from it.

    The main camera is the shot the broadcast keeps coming back to, so the
    reference is the per-pixel median of the frames most like the current
    reference, refined a few times from the median of them all. Players
    moving about change a thumbnail very little; a different camera changes
    most of it. A frame is the main camera when it differs from the
    reference by at most ``main_camera_tolerance`` times the typical
    difference among the closest frames (and never less than
    ``main_camera_min_diff``).
    """
    if not len(thumbs):
        return np.zeros(0, bool), np.zeros(0)
    ref = np.median(thumbs, axis=0)
    for _ in range(4):
        d = np.abs(thumbs - ref).mean(axis=(1, 2, 3))
        close = d <= np.quantile(d, cfg.main_camera_share)
        ref = np.median(thumbs[close], axis=0)
    d = np.abs(thumbs - ref).mean(axis=(1, 2, 3))
    typical = float(np.median(d[d <= np.quantile(d, cfg.main_camera_share)]))
    limit = max(cfg.main_camera_min_diff, cfg.main_camera_tolerance * typical)
    return d <= limit, d


# -- people on the court ------------------------------------------------------


def floor_mask(frames: list[np.ndarray]) -> np.ndarray:
    """The court floor in the main camera: its colour in the median of the frames (players gone)."""
    from .autocalibrate import _floor_mask, background

    return _floor_mask(background(frames))


def on_floor(feet: np.ndarray, floor: np.ndarray, margin_px: int = 0) -> np.ndarray:
    """For each (x, y) foot point, whether it stands on the floor mask (a few pixels of slack)."""
    if not len(feet):
        return np.zeros(0, bool)
    m = floor
    if margin_px > 0:
        m = cv2.dilate(floor.astype(np.uint8), np.ones((2 * margin_px + 1,) * 2, np.uint8)) > 0
    h, w = m.shape
    x = np.clip(np.round(feet[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.round(feet[:, 1]).astype(int), 0, h - 1)
    inside = (feet[:, 0] >= 0) & (feet[:, 0] < w) & (feet[:, 1] >= 0) & (feet[:, 1] < h + margin_px)
    return inside & m[y, x]


def net_row(feet_y: list[np.ndarray], players: int = 4) -> float | None:
    """The picture row of the net: the row that most often splits ``players`` people two and two.

    ``feet_y`` holds, for each frame, the rows of the feet of the people on
    the court. Only frames with exactly ``players`` people vote. Each votes
    for the gap between its second and third person from the top; the row
    splitting the most frames evenly wins, taken at the middle of the run
    of best rows.
    """
    half = players // 2
    gaps = [np.sort(y)[half - 1 : half + 1] for y in feet_y if len(y) == players]
    if not gaps:
        return None
    g = np.array(gaps)
    values = np.unique(g)
    rows = (values[:-1] + values[1:]) / 2 if len(values) > 1 else values
    votes = np.array([np.sum((g[:, 0] < r) & (r < g[:, 1])) for r in rows])
    best = rows[votes == votes.max()]
    return float((best.min() + best.max()) / 2)


# -- watching the video -------------------------------------------------------


def watch(
    video_path: str | Path,
    cfg: BroadcastConfig,
    detector: DetectorConfig | None = None,
    tracker=None,
    on_progress: ProgressFn | None = None,
) -> View:
    """Sample the video, find the main camera, and count the people on court in it.

    Two passes: thumbnails of every sample first (cheap), so the main camera
    is known before any person detection; then people are detected in the
    main camera's frames only. ``tracker`` is any ``PersonTracker`` (default
    YOLO with ``detector``'s settings).
    """
    from .detection import YoloPersonDetector, detect_batch

    report = on_progress or (lambda p: None)
    info = probe(video_path)
    stride = stride_for(info, cfg.sample_fps)
    total = max(1, info.frame_count // stride)

    times, thumbs = [], []
    for n, (_, t, frame) in enumerate(prefetch(iter_frames(video_path, stride), 16)):
        times.append(t)
        thumbs.append(thumbnail(frame))
        if n % 200 == 0:
            report(0.3 * min(n / total, 1.0))
    times_a = np.array(times)
    main, _ = main_camera(np.stack(thumbs) if thumbs else np.zeros((0, THUMB[1], THUMB[0], 3), np.float32), cfg)
    report(0.3)

    tracker = tracker or YoloPersonDetector(detector or DetectorConfig())
    wanted = set(np.flatnonzero(main).tolist())
    feet: dict[int, np.ndarray] = {}
    background: list[np.ndarray] = []
    every = max(1, len(wanted) // cfg.floor_frames) if wanted else 1
    frames = (
        (n, f) for n, (_, _, f) in enumerate(iter_frames(video_path, stride)) if n in wanted
    )
    done = 0
    for batch in batched(prefetch(frames, 16), (detector or DetectorConfig()).batch):
        found = detect_batch(tracker, [f for _, f in batch])
        for (n, f), people in zip(batch, found):
            feet[n] = np.array([p.foot_point for p in people], float).reshape(-1, 2)
            if n % every == 0 and len(background) < cfg.floor_frames:
                background.append(f)
        done += len(batch)
        report(0.3 + 0.7 * done / max(1, len(wanted)))

    return count_people(times_a, main, feet, floor_mask(background) if background else None, cfg)


def count_people(
    times: np.ndarray, main: np.ndarray, feet: dict[int, np.ndarray], floor: np.ndarray | None, cfg: BroadcastConfig
) -> View:
    """The View from where people's feet were in each main-camera sample."""
    n = len(times)
    on_court = np.zeros(n, int)
    near = np.zeros(n, int)
    far = np.zeros(n, int)
    court_feet: dict[int, np.ndarray] = {}
    for i, f in feet.items():
        if floor is None or not len(f):
            court_feet[i] = f[:0]
            continue
        court_feet[i] = f[on_floor(f, floor, cfg.floor_margin_px)]
        on_court[i] = len(court_feet[i])
    net = net_row([f[:, 1] for f in court_feet.values()], cfg.players)
    if net is not None:
        for i, f in court_feet.items():
            far[i] = int(np.sum(f[:, 1] < net))
            near[i] = int(np.sum(f[:, 1] >= net))
    return View(times=times, main=main.astype(bool), on_court=on_court, near=near, far=far)


# -- view.csv -----------------------------------------------------------------


def write_view(path: Path, view: View) -> None:
    from . import files

    rows = ["time_s,main,on_court,near,far"]
    rows += [
        f"{t:.3f},{int(m)},{c},{a},{b}"
        for t, m, c, a, b in zip(view.times, view.main, view.on_court, view.near, view.far)
    ]
    files.write_text(path, "\n".join(rows) + "\n")


def read_view(path: str | Path) -> View:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    col = lambda k, t: np.array([t(r[k]) for r in rows], dtype=t)  # noqa: E731
    return View(
        times=col("time_s", float), main=col("main", int).astype(bool), on_court=col("on_court", int),
        near=col("near", int), far=col("far", int),
    )
