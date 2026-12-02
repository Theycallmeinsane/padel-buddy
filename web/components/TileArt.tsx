// Drawn backgrounds for the home tiles: a padel court seen from behind the back glass,
// in the app's navy and blue, so the tiles have a picture without any photo files.
export default function TileArt({ variant }: { variant: "court" | "net" | "players" }) {
  const id = `g-${variant}`;
  return (
    <svg className="art" viewBox="0 0 300 400" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id={`${id}-sky`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#050a26" />
          <stop offset="1" stopColor="#14206b" />
        </linearGradient>
        <linearGradient id={`${id}-floor`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1f3fb0" />
          <stop offset="1" stopColor="#2d58e0" />
        </linearGradient>
        <radialGradient id={`${id}-light`} cx="0.5" cy="0" r="0.6">
          <stop offset="0" stopColor="#ffffff" stopOpacity="0.55" />
          <stop offset="1" stopColor="#ffffff" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="300" height="400" fill={`url(#${id}-sky)`} />
      {/* floodlights */}
      {[40, 150, 260].map((x) => (
        <g key={x}>
          <circle cx={x} cy="40" r="60" fill={`url(#${id}-light)`} opacity="0.35" />
          <circle cx={x} cy="40" r="4" fill="#fff" />
        </g>
      ))}
      {/* glass walls */}
      <path d="M0 150 L300 150 L300 230 L0 230 Z" fill="#0d1a5c" opacity="0.7" />
      {Array.from({ length: 13 }, (_, i) => (
        <line key={i} x1={i * 25} y1="150" x2={i * 25} y2="230" stroke="#3a4fb0" strokeWidth="1" opacity="0.6" />
      ))}
      {/* floor in perspective */}
      <path d="M-60 400 L80 230 L220 230 L360 400 Z" fill={`url(#${id}-floor)`} />
      <g stroke="#ffffff" strokeOpacity="0.85" fill="none" strokeWidth="2">
        <path d="M-60 400 L80 230 L220 230 L360 400" />
        <line x1="150" y1="230" x2="150" y2="400" />
        <line x1="40" y1="278" x2="260" y2="278" />
        <line x1="-20" y1="352" x2="320" y2="352" />
      </g>
      {variant === "net" && (
        <g>
          <path d="M20 300 L280 300 L280 260 L20 260 Z" fill="#0a1240" opacity="0.55" />
          {Array.from({ length: 27 }, (_, i) => (
            <line key={i} x1={20 + i * 10} y1="260" x2={20 + i * 10} y2="300" stroke="#cfd6ff" strokeOpacity="0.35" />
          ))}
          {Array.from({ length: 5 }, (_, i) => (
            <line key={i} x1="20" y1={260 + i * 10} x2="280" y2={260 + i * 10} stroke="#cfd6ff" strokeOpacity="0.35" />
          ))}
          <line x1="20" y1="260" x2="280" y2="260" stroke="#fff" strokeWidth="3" />
        </g>
      )}
      {variant === "players" &&
        [
          [95, 300, 1],
          [205, 300, 1],
          [120, 245, 0.6],
          [185, 245, 0.6],
        ].map(([x, y, s], i) => (
          <g key={i} transform={`translate(${x} ${y}) scale(${s})`} fill="#060c2e" opacity="0.9">
            <circle cx="0" cy="-58" r="9" />
            <path d="M-12 -46 L12 -46 L16 -10 L8 -10 L6 18 L-6 18 L-8 -10 L-16 -10 Z" />
          </g>
        ))}
      {/* ball */}
      <circle cx={variant === "court" ? 215 : 235} cy={variant === "court" ? 120 : 105} r="7" fill="#e9ff5c" />
    </svg>
  );
}
