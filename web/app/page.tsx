"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import NewMatch from "@/components/NewMatch";
import TileArt from "@/components/TileArt";
import { StatusBadge, formatTime } from "@/components/common";
import { Api, type Match } from "@/lib/api";

export default function Home() {
  const router = useRouter();
  const [matches, setMatches] = useState<Match[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    new Api()
      .listMatches()
      .then(setMatches)
      .catch((e: Error) => setError(e.message));
  }, []);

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

      <NewMatch onUploaded={(id) => router.push(`/match/?id=${id}`)} />

      <section className="card" id="matches">
        <h2>Matches</h2>
        {error && (
          <p className="error">
            Can&apos;t reach the API ({error}). Check it is running and the address in{" "}
            <Link href="/settings/">Settings</Link>.
          </p>
        )}
        {!error && matches === null && <p className="muted">Loading…</p>}
        {matches?.length === 0 && <p className="muted">No matches yet. Upload one above.</p>}
        {matches && matches.length > 0 && (
          <ul className="list">
            {matches.map((m) => (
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
