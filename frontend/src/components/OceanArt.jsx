// Hero illustration for the sign-in page (Mockup M1): light rays through water over a reef.
// Pure SVG, so no licensed photo is needed. Rays and bubbles drift gently (disabled for
// users who prefer reduced motion, see styles.css).
const BUBBLES = [
  [70, 300, 4], [96, 250, 2.5], [120, 330, 3], [380, 280, 3.5], [402, 220, 2], [430, 320, 2.5], [250, 180, 2],
];

export default function OceanArt() {
  return (
    <svg className="ocean-art" viewBox="0 0 480 340" role="img" aria-label="Sunlight shining through water onto a coral reef">
      <defs>
        <linearGradient id="oa-water" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1fa2c4" />
          <stop offset=".45" stopColor="#0b5f86" />
          <stop offset="1" stopColor="#06213d" />
        </linearGradient>
        <linearGradient id="oa-ray" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#fef3c7" stopOpacity=".75" />
          <stop offset="1" stopColor="#fef3c7" stopOpacity="0" />
        </linearGradient>
        <radialGradient id="oa-sun" cx=".5" cy="0" r=".6">
          <stop offset="0" stopColor="#fff7d6" stopOpacity=".9" />
          <stop offset="1" stopColor="#fff7d6" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="480" height="340" fill="url(#oa-water)" />
      <ellipse cx="240" cy="0" rx="260" ry="140" fill="url(#oa-sun)" />
      <g className="oa-rays" fill="url(#oa-ray)">
        <polygon points="200,0 230,0 150,260 100,260" />
        <polygon points="235,0 255,0 245,300 200,300" />
        <polygon points="262,0 290,0 360,270 310,270" />
        <polygon points="215,0 225,0 60,220 40,220" opacity=".6" />
        <polygon points="275,0 282,0 440,230 420,230" opacity=".6" />
      </g>
      <g className="oa-fish" fill="#0a3352" opacity=".7">
        <path d="M330 120 q12 -8 24 0 q-12 8 -24 0z M354 120 l8 -6 v12z" />
        <path d="M300 140 q8 -5 16 0 q-8 5 -16 0z M316 140 l6 -4 v8z" />
        <path d="M120 150 q10 -6 20 0 q-10 6 -20 0z M140 150 l7 -5 v10z" />
      </g>
      <path d="M0 290 Q60 250 120 285 T240 280 T360 282 T480 270 V340 H0z" fill="#082a45" />
      {/* coral */}
      <g strokeLinecap="round" fill="none">
        <path d="M60 300 v-40 m0 18 l-14 -16 m14 6 l14 -18" stroke="#f97316" strokeWidth="7" />
        <path d="M150 305 v-30 m0 10 l-10 -12 m10 4 l12 -14" stroke="#ec4899" strokeWidth="6" />
        <path d="M330 300 v-36 m0 14 l-12 -14 m12 4 l14 -16" stroke="#eab308" strokeWidth="6" />
        <path d="M420 298 v-26 m0 10 l-9 -10 m9 2 l10 -12" stroke="#22c55e" strokeWidth="6" />
      </g>
      <g fill="#7c3aed" opacity=".85">
        <circle cx="230" cy="300" r="16" />
        <circle cx="250" cy="296" r="12" />
        <circle cx="214" cy="304" r="10" />
      </g>
      <path d="M380 312 l6 -12 l6 12 l-12 -7 h12z" fill="#eab308" />
      <g className="oa-bubbles" fill="none" stroke="#cffafe" strokeOpacity=".7">
        {BUBBLES.map(([x, y, r], i) => <circle key={i} cx={x} cy={y} r={r} />)}
      </g>
    </svg>
  );
}
