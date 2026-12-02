"""Background worker: claims analysis jobs and runs the engine on them.

Run one per GPU (or one on your laptop):

    padel-worker
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import socket
import threading
import traceback
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import jobs
from .db import Database, Job, Match, mode_of
from .settings import Settings, get_settings
from .storage import LocalStorage

log = logging.getLogger("padel.worker")

COPY_SPARE_BYTES = 2_000_000_000  # left free beside a browser copy, for uploads and analysis

# (video, run_dir, calibration | None, engine config, on_progress, tags=[...], fixes=[...]) -> anything;
# ``fixes`` is only passed when the match has some.
Runner = Callable[..., object]


def engine_runner(video: Path, run_dir: Path, calibration, config, on_progress, tags=(), fixes=()) -> object:
    from padel_engine.pipeline import run_match
    from padel_engine.tags import Fix, Tag

    return run_match(
        video, run_dir, calibration, config, on_progress=on_progress, tags=[Tag.from_dict(t) for t in tags],
        fixes=[Fix.from_dict(f) for f in fixes],
    )


def engine_relabeler(video: Path, run_dir: Path, calibration, config, on_progress, tags=(), fixes=()) -> object:
    from padel_engine.pipeline import apply_tags
    from padel_engine.tags import Fix, Tag

    return apply_tags(
        video, run_dir, calibration, [Tag.from_dict(t) for t in tags], config, on_progress,
        fixes=[Fix.from_dict(f) for f in fixes],
    )


def process(
    session: Session, job: Job, storage: LocalStorage, runner: Runner = engine_runner,
    relabeler: Runner = engine_relabeler,
) -> None:
    from padel_engine.calibration import Calibration
    from padel_engine.config import EngineConfig

    job_id, match_id = job.id, job.match_id  # the rows may be gone after a stop
    match = session.get(Match, match_id)
    if match is None:
        jobs.finish(session, job, error="match was deleted")
        return
    match.status = "processing"
    session.commit()
    tags = list(match.tags or [])
    extra = {"fixes": list(match.fixes)} if match.fixes else {}
    try:
        # The match's tab decides whose rules find the points, unless the job says otherwise.
        config = EngineConfig.model_validate({"mode": mode_of(match), **(job.config or {})})
        calib = None
        if match.calibration:
            c = match.calibration
            calib = Calibration.from_points(
                {n: (float(u), float(v)) for n, (u, v) in c["points"].items()}, tuple(c["image_size"])
            )
        video = storage.video_path(match.id, match.video_ext)
        if job.kind == "relabel":
            if calib is None:
                raise ValueError("Tags need the court calibrated and the match analysed")
            relabeler(
                video, storage.run_dir(match.id), calib, config, jobs.ProgressReporter(session, job), tags=tags,
                **extra,
            )
        else:
            run_dir = storage.reset_run(match.id)
            runner(video, run_dir, calib, config, jobs.ProgressReporter(session, job), tags=tags, **extra)
        _take_names(session, match, tags, storage.run_dir(match.id) / "summary.json")
    except jobs.Stopped:
        session.rollback()
        log.info("job %s stopped", job_id)
        job = session.get(Job, job_id)
        if job is not None:
            jobs.finish(session, job, stopped=True)
        else:
            storage.delete(match_id)  # the match was deleted while it ran: what the job wrote goes too
        return
    except Exception as exc:  # the job records the failure; the worker keeps going
        log.error("job %s failed:\n%s", job.id, traceback.format_exc())
        session.rollback()
        jobs.finish(session, job, error=f"{type(exc).__name__}: {exc}")
        return
    jobs.finish(session, job)


def _take_names(session: Session, match: Match, tags: list[dict], summary_path: Path) -> None:
    """Give players the names their tags settled on, and mark which tags held.

    ``tags`` is the list the engine was given; tags added meanwhile wait for
    the job queued after them. A name a tag puts on one player is taken off
    any other; names given without a tag stay where they are otherwise.
    """
    if not tags or not summary_path.exists():
        return
    session.refresh(match)  # tags and names may have changed while the job ran
    summary = json.loads(summary_path.read_bytes())
    named = summary.get("names", {})
    missed = set(summary.get("unmatched_tags", []))
    held = {t["id"]: k not in missed for k, t in enumerate(tags)}
    match.tags = [{**t, "applied": held.get(t["id"], t.get("applied"))} for t in match.tags or []]
    # A name only tags gave, none of which held any more (say the person was then
    # tagged as not a player), comes off the player it was shown on straight away.
    by_tags = {t["name"].casefold() for t in match.tags if t.get("name") and not t.get("not_player")}
    holding = {t["name"].casefold() for t in match.tags if t.get("name") and t.get("applied") is not False}
    dropped = by_tags - holding
    taken = {v.casefold() for v in named.values()}
    names = {
        pid: n for pid, n in (match.player_names or {}).items()
        if n.casefold() not in taken and n.casefold() not in dropped
    }
    names.update(named)
    match.player_names = names or None


def run_once(
    db: Database, storage: LocalStorage, worker: str, runner: Runner = engine_runner,
    relabeler: Runner = engine_relabeler,
) -> bool:
    """Process one job if there is one. Returns whether a job ran."""
    with db.sessions() as session:
        job = jobs.claim_next(session, worker)
        if job is None:
            return False
        log.info("running %s job %s for match %s", job.kind, job.id, job.match_id)
        process(session, job, storage, runner, relabeler)
        return True


def make_cuts(db: Database, storage: LocalStorage) -> bool:
    """Cut one clip someone asked for by its times. Returns whether one was waiting.

    Each is cut frame-accurately to H.264, like the analysis's clips, so
    every browser plays it; downloads are cut from the original instead
    (``/cuts/{id}/original``). The oldest match's clips go first.
    """
    from padel_engine.clips import cut
    from padel_engine.config import EngineConfig

    with db.sessions() as session:
        todo = next((
            (m.id, m.video_ext, c) for m in session.scalars(select(Match).order_by(Match.created_at))
            for c in m.cuts or [] if c.get("status") == "waiting"
        ), None)
    if todo is None:
        return False
    match_id, ext, c = todo
    dest = storage.cut_path(match_id, c["id"])
    tmp = dest.with_name(f".{dest.name}.tmp.mp4")  # a half-made clip is never served
    log.info("cutting %s-%s s of match %s", c["start_s"], c["end_s"], match_id)
    error = None
    try:
        clips = EngineConfig().clips
        dest.parent.mkdir(parents=True, exist_ok=True)
        cut(storage.video_path(match_id, ext), c["start_s"], c["end_s"], tmp, clips.video_crf,
            encoder=clips.video_encoder)
        tmp.replace(dest)
    except Exception as exc:  # the clip records the failure; the worker keeps going
        log.error("cutting a clip of match %s failed:\n%s", match_id, traceback.format_exc())
        error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        tmp.unlink(missing_ok=True)
    with db.sessions() as session:
        match = session.get(Match, match_id)  # read again: clips may have been added or deleted meanwhile
        if match is None:
            storage.delete(match_id)
        elif not any(x["id"] == c["id"] for x in match.cuts or []):
            storage.delete_cut(match_id, c["id"])
        else:
            match.cuts = [
                {**x, "status": "failed" if error else "done", "error": error} if x["id"] == c["id"] else x
                for x in match.cuts
            ]
            session.commit()
    return True


def make_web_copy(db: Database, storage: LocalStorage, checked: set[str]) -> bool:
    """Make one missing browser copy of an uploaded video. Returns whether one was made.

    Phone videos are often HEVC, which many browsers play as sound over a
    blank picture, so the app's "Full match" plays an H.264 copy instead.
    The worker makes it while it has no jobs; ``checked`` holds the matches
    already looked at, so each video is probed once.
    """
    from padel_engine.clips import browser_copy
    from padel_engine.video import plays_in_browsers

    with db.sessions() as session:
        matches = session.execute(
            select(Match.id, Match.video_ext).where(Match.status.not_in(("created", "uploading", "failed")))
        ).all()
    for match_id, ext in matches:
        if match_id in checked:
            continue
        checked.add(match_id)
        video, web = storage.video_path(match_id, ext), storage.web_video_path(match_id)
        if web.exists() or not video.exists() or plays_in_browsers(video):
            continue
        # The copy is about as big as the original; filling the disk would stop uploads and analysis.
        need, free = video.stat().st_size + COPY_SPARE_BYTES, shutil.disk_usage(web.parent).free
        if free < need:
            log.warning(
                "not making a browser copy of match %s's video: it needs about %.1f GB and %.1f GB is free. "
                "Free some space and restart Padel Buddy to make it.",
                match_id, need / 1e9, free / 1e9,
            )
            continue
        log.info("making a browser copy of match %s's video", match_id)
        try:
            browser_copy(video, web)
        except Exception:  # the match may be deleted meanwhile; the original still plays where it can
            log.error("browser copy of match %s failed:\n%s", match_id, traceback.format_exc())
            return False
        return True
    return False


def run_forever(settings: Settings, stop: threading.Event) -> None:
    """Poll for jobs until ``stop`` is set (checked between jobs)."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)  # the worker may start before the API
    if settings.anthropic_api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        # The engine reads the key from the environment; .env alone doesn't put it there.
        os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key.get_secret_value()
    db = Database(settings.db_url)
    db.create_all()
    storage = LocalStorage(settings.data_dir)
    name = f"{socket.gethostname()}:{id(db)}"
    checked: set[str] = set()

    log.info("worker %s polling %s", name, settings.db_url.split("@")[-1])
    while not stop.is_set():
        with db.sessions() as s:
            if n := jobs.requeue_stale(s, settings.stale_job_s):
                log.warning("re-queued %d stale job(s)", n)
        # Clips cut by hand take seconds, so they go before an analysis that takes an hour.
        if not make_cuts(db, storage) and not run_once(db, storage, name) and not make_web_copy(db, storage, checked):
            stop.wait(settings.worker_poll_s)


def main(settings: Settings | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    stop = threading.Event()

    def on_signal(*_):
        stop.set()
        log.info("stopping after the current job")

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    run_forever(settings or get_settings(), stop)


if __name__ == "__main__":  # pragma: no cover
    main()
