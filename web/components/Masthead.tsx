"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Matches" },
  { href: "/players/", label: "Players" },
  { href: "/settings/", label: "Settings" },
];

// Padel Buddy's own mark: a slanted racket in royal blue with a coral ball.
export function Logo() {
  return (
    <svg viewBox="0 0 48 48" aria-hidden="true">
      <g transform="rotate(-28 24 24)">
        <rect x="13" y="4" width="20" height="25" rx="10" fill="none" stroke="#4f63ff" strokeWidth="4.5" />
        <rect x="20.5" y="28" width="5" height="15" rx="2" fill="#4f63ff" />
        <circle cx="19.5" cy="13" r="1.4" fill="#4f63ff" />
        <circle cx="26.5" cy="13" r="1.4" fill="#4f63ff" />
        <circle cx="23" cy="19" r="1.4" fill="#4f63ff" />
      </g>
      <circle cx="38" cy="37" r="5" fill="#f2764b" />
    </svg>
  );
}

export default function Masthead() {
  const path = usePathname() ?? "/";
  const isOn = (href: string) =>
    href === "/" ? path === "/" || path.startsWith("/match") : path.startsWith(href.replace(/\/$/, ""));
  return (
    <header className="masthead">
      <div className="bar brandbar">
        <Link href="/" className="brand" aria-label="Padel Buddy home">
          <Logo />
          <span className="name">
            <strong>Padel Buddy</strong>
            <span className="eyebrow">Match analysis</span>
          </span>
        </Link>
        <Link href="/#new-match" className="upload-cta">Upload match</Link>
      </div>
      <nav className="bar main" aria-label="Main">
        {LINKS.map((l) => (
          <Link key={l.href} href={l.href} className={isOn(l.href) ? "on" : ""} aria-current={isOn(l.href) ? "page" : undefined}>
            {l.label}
          </Link>
        ))}
      </nav>
    </header>
  );
}
