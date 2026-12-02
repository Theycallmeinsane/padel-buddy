"use client";

import { useMemo, useState } from "react";
import type { Api, LeftOut, Results } from "@/lib/api";
import { pointSpan, type PointEdits } from "@/lib/points";
import { endingLabel } from "@/lib/shots";
import { formatTime } from "./common";
import PointTrim from "./PointTrim";

/** Every point of the match, rally by rally: play it in the viewer, or download it on its own. */
export default function Points({
  api,
  matchId,
  data,
  names = {},
  onSeek,
  edits = {},
  durationS = null,
  onEdit,
  onReset,
}: {
  api: Api;
  matchId: string;
  data: Results;
  names?: Record<string, string>;
  onSeek?: (t: number) => void;
  edits?: PointEdits;
  durationS?: number | null;
  // Moving a point's start and end by hand; without these the points can't be adjusted.
  onEdit?: (index: number, start: number, end: number) => Promise<string | null>;
  onReset?: (index: number) => Promise<string | null>;
}) {
  const [adjusting, setAdjusting] = useState<number | null>(null);
  const rallies = useMemo(() => data.clips?.rallies ?? [], [data.clips]);
  const endings = useMemo(() => new Map((data.shots?.points ?? []).map((p) => [p.rally, p])), [data.shots]);
  const leftOut = data.clips?.left_out ?? [];
  if (!rallies.length) return leftOut.length ? <LeftOutCard items={leftOut} onSeek={onSeek} /> : null;
  const clips = rallies.filter((r) => r.clip).length;
  const span = (r: (typeof rallies)[number]) => pointSpan(r, data.clips, edits, durationS);
  const open = adjusting === null ? undefined : rallies.find((r) => r.index === adjusting);
  const openSpan = open ? span(open) : null;
  return (
    <section className="card">
      <div className="row" style={{ marginBottom: 4 }}>
        <h2 className="grow" style={{ margin: 0 }}>
          Every point
        </h2>
        <span className="muted small">{rallies.length} points</span>
      </div>
      <p className="muted small" style={{ marginTop: 0 }}>
        {onSeek ? "Play any point in the viewer above" : "Every point of the match"}
        {clips ? ", or download it as a clip of its own." : "."}
        {clips && onEdit
          ? " Each download runs 5 s past where the point seemed to end; if a split is off, Adjust it and drag its start and end."
          : ""}
      </p>
      {open && openSpan && onEdit && onReset && (
        <PointTrim
          api={api}
          matchId={matchId}
          label={`point ${open.index + 1}`}
          span={[openSpan.start, openSpan.end]}
          edited={openSpan.edited}
          durationS={durationS}
          onSave={(a, b) => onEdit(open.index, a, b)}
          onReset={() => onReset(open.index)}
          onClose={() => setAdjusting(null)}
        />
      )}
      <ul className="points">
        {rallies.map((r) => {
          const ending = endings.get(r.index);
          const shots = ending?.shots ?? r.hits;
          const cut = r.clip ? span(r) : null;
          return (
            <li key={r.index}>
              {onSeek ? (
                <button className="play" onClick={() => onSeek(r.start_s - 2)} aria-label={`Play point ${r.index + 1}`}>
                  ▶
                </button>
              ) : (
                <span />
              )}
              <span className="info">
                <strong>Point {r.index + 1}</strong>
                <span className={cut?.edited ? "edited" : "muted"} title={cut?.edited ? "Adjusted by hand" : undefined}>
                  {formatTime(cut?.edited ? cut.start : r.start_s)}
                  {cut?.edited ? " ✎" : ""}
                </span>
                <span className="muted">{Math.round(cut?.edited ? cut.end - cut.start : r.end_s - r.start_s)} s</span>
                <span className="muted">
                  {shots} shot{shots === 1 ? "" : "s"}
                </span>
                <span className="ending">{endingLabel(ending, names)}</span>
              </span>
              {r.clip ? (
                <span className="actions small">
                  {onEdit && (
                    <button className="link small" onClick={() => setAdjusting(r.index)}>
                      Adjust
                    </button>
                  )}
                  <a href={api.originalUrl(matchId, r.clip)} download>
                    Download
                  </a>
                </span>
              ) : (
                <span />
              )}
            </li>
          );
        })}
      </ul>
      {leftOut.length > 0 && <LeftOutList items={leftOut} onSeek={onSeek} />}
    </section>
  );
}

const RULE_NAME: Record<string, string> = {
  B1: "Main camera",
  B2: "Four players",
  B3: "Two a side",
  B4: "One ball",
  B5: "Point length",
};

/** Broadcast mode: hitting that was not counted as a point, each with the rule that left it out. */
function LeftOutList({ items, onSeek }: { items: LeftOut[]; onSeek?: (t: number) => void }) {
  const byRule = new Map<string, number>();
  for (const x of items) byRule.set(x.rule, (byRule.get(x.rule) ?? 0) + 1);
  return (
    <details className="left-out" style={{ marginTop: 12 }}>
      <summary>
        Left out, not match play: {items.length} stretch{items.length === 1 ? "" : "es"} (
        {[...byRule].map(([rule, n]) => `${n} ${RULE_NAME[rule] ?? rule}`).join(", ")})
      </summary>
      <ul className="points">
        {items.map((x) => (
          <li key={`${x.start_s}-${x.rule}`}>
            {onSeek ? (
              <button className="play" onClick={() => onSeek(x.start_s - 2)} aria-label={`Play ${formatTime(x.start_s)}`}>
                ▶
              </button>
            ) : (
              <span />
            )}
            <span className="info">
              <span className="badge" title={RULE_NAME[x.rule]}>{x.rule}</span>
              <span>{formatTime(x.start_s)}</span>
              <span className="muted">{Math.round(x.end_s - x.start_s)} s</span>
              <span className="muted reason">{x.reason}</span>
            </span>
            <span />
          </li>
        ))}
      </ul>
    </details>
  );
}

function LeftOutCard({ items, onSeek }: { items: LeftOut[]; onSeek?: (t: number) => void }) {
  return (
    <section className="card">
      <h2>Every point</h2>
      <p className="muted">No match play was found: everything heard broke one of the broadcast rules.</p>
      <LeftOutList items={items} onSeek={onSeek} />
    </section>
  );
}
