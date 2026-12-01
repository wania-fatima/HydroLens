// HydroLens droplet logo (as in the SRS mockups). Same artwork as public/favicon.svg.
export function Droplet({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <defs>
        <linearGradient id="hl-drop" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#67e8f9" />
          <stop offset="1" stopColor="#0891b2" />
        </linearGradient>
      </defs>
      <path d="M16 2.5C16 2.5 5.5 14.2 5.5 20.5a10.5 10.5 0 0 0 21 0C26.5 14.2 16 2.5 16 2.5z" fill="url(#hl-drop)" />
      <path d="M11 21a5 5 0 0 0 5 5" stroke="#ecfeff" strokeWidth="2" strokeLinecap="round" fill="none" opacity=".8" />
    </svg>
  );
}

export default function Logo({ size = 22 }) {
  return (
    <span className="logo">
      <Droplet size={size} />
      <span className="logo-text">HydroLens</span>
    </span>
  );
}
