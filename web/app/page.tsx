"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import NewMatch from "@/components/NewMatch";
import TileArt from "@/components/TileArt";
import { StatusBadge, formatTime } from "@/components/common";
import { Api, type Match } from "@/lib/api";
import { DEFAULT_MODE, MODES, MODE_BLURB, MODE_LABEL, RULES, isMode, type Mode } from "@/lib/modes";

const TAB_KEY = "padel-buddy.tab";

export default function Home() {
  const router = useRouter();
  const [matches, setMatches] = useState<Match[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Mode>(DEFAULT_MODE);

  useEffect(() => {
    new Api()
      .listMatches()
      .then(setMatches)
      .catch((e: Error) => setError(e.message));
    try {
      const fromUrl = new URLSearchParams(window.location.search).get("tab");
      const saved = fromUrl ?? localStorage.getItem(TAB_KEY);
      if (isMode(saved)) setTab(saved);
    } catch {
      // no storage: the default tab
    }
  }, []);

  function pickTab(m: Mode) {
    setTab(m);
    try {
      localStorage.setItem(TAB_KEY, m);
    } catch {
      // not remembered, that's all
    }
  }

  const inTab = matches?.filter((m) => (m.mode ?? "personal") === tab) ?? null;
  const analysed = matches?.filter((m) => m.status === "done").length ?? 0;

  return (
    <>
      <h1 className="sr-only">Matches</h1>
      <div className="tiles">
        <a className="tile" href="#new-match">
          <TileArt variant="court" />
          <span className="tag badge">Kick off</span>
          <p className="title">New match</p>
          <p className="sub">Upload a video</p>
          <p className="note">Clips, highlights, shots and a report</p>
        </a>
        <a className="tile blue" href="#matches">
          <TileArt variant="net" />
          <span className="tag badge">{matches ? `${analysed} analysed` : "Your record"}</span>
          <p className="title">Matches</p>
          <p className="sub">Your record</p>
          <p className="note">
            {matches === null ? "Loading…" : matches.length === 0 ? "No matches yet" : `${matches.length} match${matches.length === 1 ? "" : "es"}`}
          </p>
        </a>
        <Link className="tile" href="/players/">
          <TileArt variant="players" />
          <span className="tag badge">Squad</span>
          <p className="title">Players</p>
          <p className="sub">Highlights &amp; stats</p>
          <p className="note">Everyone you named, across matches</p>
        </Link>
      </div>

      <div className="mode-tabs" role="tablist" aria-label="Kind of match">
        {MODES.map((m) => (
          <button
            key={m}
            role="tab"
            aria-selected={tab === m}
            className={tab === m ? "on" : ""}
            onClick={() => pickTab(m)}
          >
            {MODE_LABEL[m]}
            {matches && (
              <span className="count">{matches.filter((x) => (x.mode ?? "personal") === m).length}</span>
            )}
          </button>
        ))}
      </div>
      <section className="card mode-rules">
        <p style={{ marginTop: 0 }}>{MODE_BLURB[tab]}</p>
        <details>
          <summary>{tab === "broadcast" ? "The rules for a point" : "How rallies are found"}</summary>
          <ul className="rules">
            {RULES[tab].map((r) => (
              <li key={r.id}>
                <span className="badge">{r.id}</span> <strong>{r.name}.</strong> {r.rule}
              </li>
            ))}
          </ul>
        </details>
      </section>

      <NewMatch mode={tab} onUploaded={(id) => router.push(`/match/?id=${id}`)} />

      <section className="card" id="matches">
        <h2>{MODE_LABEL[tab]} matches</h2>
        {error && (
          <p className="error">
            Can&apos;t reach the API ({error}). Check it is running and the address in{" "}
            <Link href="/settings/">Settings</Link>.
          </p>
        )}
        {!error && matches === null && <p className="muted">Loading…</p>}
        {inTab?.length === 0 && <p className="muted">No matches in this tab yet. Upload one above.</p>}
        {inTab && inTab.length > 0 && (
          <ul className="list">
            {inTab.map((m) => (
              <li key={m.id}>
                <Link className="item" href={`/match/?id=${m.id}`}>
                  <span className="grow">
                    <strong>{m.title}</strong>
                    <br />
                    <span className="muted small">
                      {new Date(m.created_at).toLocaleString()}
                      {m.duration_s ? ` · ${formatTime(m.duration_s)}` : ""}
                    </span>
                  </span>
                  <StatusBadge status={m.status} />
                </Link>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}
