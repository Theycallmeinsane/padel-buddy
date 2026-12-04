"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Api, ApiError, type AutoCalibration, type Keypoint, type Match } from "@/lib/api";
import { formatTime } from "./common";
import { cameraAdvice } from "@/lib/checks";

// Court lines in metres (x 0..10 left to right from the camera, y 0..20 from
// the camera's back wall to the far one). Mirrors padel_engine/court.py.
const LINES: [number, number, number, number][] = [
  [0, 0, 10, 0], [0, 20, 10, 20], [0, 0, 0, 20], [10, 0, 10, 20],
  [0, 3.05, 10, 3.05], [0, 16.95, 10, 16.95],
  [5, 2.85, 5, 17.15],
];

const MAX_ERROR_M = 0.5; // average disagreement of the points beyond which tracking goes wrong

type Props = {
  api: Api;
  matchId: string;
  durationS: number | null;
  onSaved: () => void;
  onCancel: () => void;
};

export default function Calibrator({ api, matchId, durationS, onSaved, onCancel }: Props) {
  const [keypoints, setKeypoints] = useState<Keypoint[]>([]);
  const [t, setT] = useState(Math.min(5, durationS ?? 5));
  const [size, setSize] = useState<[number, number] | null>(null);
  const [points, setPoints] = useState<Record<string, [number, number]>>({});
  const [order, setOrder] = useState<string[]>([]); // names in the order they were clicked
  const [step, setStep] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  // Saved, but the points disagree: stay open so they can be fixed, or kept on purpose.
  const [warning, setWarning] = useState<string | null>(null);
  // Points proposed by "Find the court for me", with the court lines it fitted, until a point is clicked.
  const [auto, setAuto] = useState<AutoCalibration | null>(null);
  const [finding, setFinding] = useState(false);
  const img = useRef<HTMLImageElement>(null);

  // Other calibrated matches: one filmed by the same camera (a tournament court on TV, the same phone stand) fits.
  const [others, setOthers] = useState<Match[]>([]);

  useEffect(() => {
    api.keypoints().then(setKeypoints).catch((e: Error) => setError(e.message));
    api
      .listMatches()
      .then((all) => setOthers(all.filter((m) => m.calibrated && m.id !== matchId)))
      .catch(() => setOthers([]));
  }, [api, matchId]);

  async function copyFrom(otherId: string) {
    if (!otherId) return;
    setError(null);
    setWarning(null);
    try {
      const got = await api.calibrationPoints(otherId);
      // Same camera, maybe saved at another resolution: scale the points to this video's frames.
      const [sx, sy] = size ? [size[0] / got.image_size[0], size[1] / got.image_size[1]] : [1, 1];
      const known = keypoints.filter((k) => k.name in got.points).map((k) => k.name);
      setPoints(
        Object.fromEntries(
          known.map((n) => [n, [got.points[n][0] * sx, got.points[n][1] * sy] as [number, number]]),
        ),
      );
      setOrder(known);
      setStep(keypoints.length);
      setAuto(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : (e as Error).message);
    }
  }

  const current = keypoints[step];
  const frameUrl = useMemo(() => api.frameUrl(matchId, t), [api, matchId, t]);
  const count = Object.keys(points).length;

  function click(e: React.MouseEvent<HTMLImageElement>) {
    if (!current || !img.current) return;
    const r = img.current.getBoundingClientRect();
    const x = ((e.clientX - r.left) * img.current.naturalWidth) / r.width;
    const y = ((e.clientY - r.top) * img.current.naturalHeight) / r.height;
    setAuto(null); // a hand-placed point replaces the proposal's lines with the points themselves
    setPoints({ ...points, [current.name]: [Math.round(x * 10) / 10, Math.round(y * 10) / 10] });
    setOrder([...order.filter((n) => n !== current.name), current.name]);
    setStep(step + 1);
  }

  async function findCourt() {
    setFinding(true);
    setError(null);
    setWarning(null);
    try {
      const found = await api.autoCalibration(matchId, t);
      const known = keypoints.filter((k) => k.name in found.points).map((k) => k.name);
      setPoints(Object.fromEntries(known.map((n) => [n, found.points[n]])));
      setOrder(known);
      setStep(keypoints.length);
      setAuto(found);
    } catch (e) {
      setAuto(null);
      setError(
        (e instanceof ApiError ? e.message : (e as Error).message) +
          " You can try another frame with the slider, or click the points yourself.",
      );
    } finally {
      setFinding(false);
    }
  }

  function clearAll() {
    setPoints({});
    setOrder([]);
    setStep(0);
    setAuto(null);
  }

  function undo() {
    const last = order[order.length - 1];
    if (!last) return;
    const { [last]: _, ...rest } = points;
    setAuto(null);
    setPoints(rest);
    setOrder(order.slice(0, -1));
    setStep(keypoints.findIndex((k) => k.name === last));
  }

  async function save() {
    if (!size) return;
    setSaving(true);
    setError(null);
    setWarning(null);
    try {
      const res = await api.saveCalibration(matchId, size, points);
      const low = cameraAdvice(res.camera_height_m);
      if (res.reprojection_error_m > MAX_ERROR_M) {
        setWarning(
          `Saved, but the points disagree by ${(res.reprojection_error_m * 100).toFixed(0)} cm on average, ` +
            "so players will be tracked in the wrong places. Check each point is on the right line, " +
            "then save again.",
        );
        return;
      }
      if (low) {
        setWarning(`Saved. ${low}`);
        return;
      }
      onSaved();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : (e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div>
      <p className="small muted" style={{ marginTop: 0 }}>
        Press <strong>Find the court for me</strong> to have the court found from its white lines, or click each
        highlighted point on the frame where the court lines meet the floor. Skip any point you can&apos;t see.
        Four points is the minimum; six or more spread over the court work best. TV broadcasts film from too high
        for the court to be found by itself: click the points once, then other matches from the same court can use
        them.
      </p>
      <div className="calib">
        <div>
          <div className="frame">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              ref={img}
              src={frameUrl}
              alt="Video frame to calibrate on"
              onClick={click}
              onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
            />
            {size && auto && (
              <svg className="fit-lines" viewBox={`0 0 ${size[0]} ${size[1]}`} preserveAspectRatio="none" aria-hidden>
                {auto.lines.map((line, i) => (
                  <polyline key={i} points={line.map(([x, y]) => `${x},${y}`).join(" ")} />
                ))}
              </svg>
            )}
            {size &&
              Object.entries(points).map(([name, [x, y]]) => (
                <div key={name} className="pt" style={{ left: `${(x / size[0]) * 100}%`, top: `${(y / size[1]) * 100}%` }}>
                  <span>{name.replaceAll("_", " ")}</span>
                </div>
              ))}
          </div>
          {durationS ? (
            <div className="row small" style={{ marginTop: 8 }}>
              <span className="muted">Frame at {formatTime(t)}</span>
              <input
                className="grow"
                type="range"
                min={0}
                max={Math.max(0, Math.floor(durationS - 1))}
                value={t}
                onChange={(e) => setT(Number(e.target.value))}
                aria-label="Choose a frame without players blocking the lines"
              />
            </div>
          ) : null}
        </div>
        <div>
          <svg className="court-diagram" viewBox="-1.5 -1.5 13 24" role="img" aria-label="Court diagram">
            <rect x={0} y={0} width={10} height={20} fill="var(--surface-2)" />
            {LINES.map(([x1, y1, x2, y2], i) => (
              <line key={i} x1={x1} y1={20 - y1} x2={x2} y2={20 - y2} stroke="var(--muted)" strokeWidth={0.12} />
            ))}
            <line x1={-0.4} y1={10} x2={10.4} y2={10} stroke="var(--text)" strokeWidth={0.2} />
            {keypoints.map((k) => {
              const done = k.name in points;
              const on = current?.name === k.name;
              return (
                <circle
                  key={k.name}
                  cx={k.x_m}
                  cy={20 - k.y_m}
                  r={on ? 0.7 : 0.35}
                  fill={done ? "var(--accent)" : on ? "none" : "var(--muted)"}
                  stroke={on ? "#ff3b30" : "none"}
                  strokeWidth={0.25}
                />
              );
            })}
            <text x={5} y={22} textAnchor="middle" fontSize={0.9} fill="var(--muted)">camera side</text>
          </svg>
          <p style={{ margin: "8px 0" }}>
            {current ? (
              <>
                Click: <strong>{current.name.replaceAll("_", " ")}</strong>
                {current.name.startsWith("net") && (
                  <span className="small muted" style={{ display: "block" }}>
                    Where the net meets the floor, not its top: from a high camera the top is a long way off. Skip
                    it if you can&apos;t see the floor there.
                  </span>
                )}
              </>
            ) : (
              <strong>All points done</strong>
            )}
          </p>
          <div className="row small">
            <button onClick={findCourt} disabled={finding || !keypoints.length}>
              {finding ? "Looking for the lines…" : "Find the court for me"}
            </button>
          </div>
          {others.length > 0 && (
            <label className="small" style={{ display: "block", marginTop: 8 }}>
              <span className="muted">Same camera as another match? </span>
              <select value="" onChange={(e) => copyFrom(e.target.value)} disabled={!keypoints.length}>
                <option value="">Use its court…</option>
                {others.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.title} ({new Date(m.created_at).toLocaleDateString()})
                  </option>
                ))}
              </select>
            </label>
          )}
          <div className="row small" style={{ marginTop: 8 }}>
            <button onClick={() => setStep(step + 1)} disabled={!current}>Skip</button>
            <button onClick={undo} disabled={!order.length}>Undo</button>
            <button onClick={clearAll} disabled={!order.length}>Clear</button>
          </div>
          {auto && (
            <p className="small" role="status">
              Found from the lines in {auto.frames_used} frame{auto.frames_used === 1 ? "" : "s"}, camera about{" "}
              {auto.camera_height_m.toFixed(1)} m high. Check the yellow lines sit on the court lines, then Save.
              The far end could be off by about {Math.max(5, Math.round(auto.far_error_m * 100))} cm.
            </p>
          )}
          <p className="small muted">{count} point{count === 1 ? "" : "s"} placed</p>
          <div className="row">
            <button className="primary" onClick={save} disabled={count < 4 || saving || !size}>
              {saving ? "Saving…" : "Save"}
            </button>
            {/* After a save with a warning the points are kept, so closing must show them. */}
            <button onClick={warning ? onSaved : onCancel}>Cancel</button>
          </div>
        </div>
      </div>
      {warning && (
        <div className="row small" role="alert">
          <p className="error grow" style={{ margin: 0 }}>{warning}</p>
          <button onClick={onSaved}>Keep these points</button>
        </div>
      )}
      {error && <p className="error small">{error}</p>}
    </div>
  );
}
