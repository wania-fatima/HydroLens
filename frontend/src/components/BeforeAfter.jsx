// Before/after slider: drag (or use arrow keys) to reveal the original under the enhanced image.
// A real <input type="range"> drives it, so it works with mouse, touch and keyboard (UI-7).
import { useState } from "react";

export default function BeforeAfter({ beforeUrl, afterUrl, width, height, beforeLabel = "Original", afterLabel = "Enhanced" }) {
  const [pos, setPos] = useState(50);
  return (
    <div className="ba" style={{ aspectRatio: `${width} / ${height}` }}>
      <img src={afterUrl} alt={afterLabel} draggable="false" />
      <img src={beforeUrl} alt={beforeLabel} draggable="false" className="ba-before" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} />
      <span className="ba-tag left">{beforeLabel}</span>
      <span className="ba-tag right">{afterLabel}</span>
      <div className="ba-line" style={{ left: `${pos}%` }} aria-hidden="true"><span /></div>
      <input type="range" min="0" max="100" step="0.5" value={pos} onChange={(e) => setPos(Number(e.target.value))}
        aria-label="Slide to compare original and enhanced image" aria-valuetext={`${Math.round(pos)}% original`} />
    </div>
  );
}
