"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Matches" },
  { href: "/players/", label: "Players" },
  { href: "/settings/", label: "Settings" },
];

export default function Masthead() {
  const path = usePathname() ?? "/";
  const isOn = (href: string) =>
    href === "/" ? path === "/" || path.startsWith("/match") : path.startsWith(href.replace(/\/$/, ""));
  return (
    <header className="masthead">
      <div className="bar brandbar">
        <Link href="/" className="brand" aria-label="Match Up home">
          <span className="name">
            <strong>Match Up</strong>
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
