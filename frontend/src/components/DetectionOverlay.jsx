// Colour-coded boxes with "Species NN%" labels (FR2.4, FR2.5, FR5.3, UI-4, UI-6), drawn in the
// processed image's own pixel space so they line up at any display size or zoom level.
// Interactive: hovering or clicking a box (or a list item, via `active`) highlights it.
import { SPECIES_COLORS } from "../constants.js";

export const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
export const pct = (c) => `${Math.round(c * 100)}%`;

export default function DetectionOverlay({ width, height, detections, active = null, onActive }) {
  const font = Math.max(14, Math.round(width / 55));
  const stroke = Math.max(2, width / 400);
  return (
    <svg className={`overlay${active != null ? " has-active" : ""}`} viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none" role="group" aria-label={`${detections.length} detected species`}>
      {detections.map((d, i) => {
        const { x1, y1, x2, y2 } = d.bbox;
        const color = SPECIES_COLORS[d.class_name];
        const label = `${cap(d.class_name)} ${pct(d.confidence)}`;
        const tw = label.length * font * 0.58 + 10;
        const ty = y1 - font - 8 < 0 ? y1 : y1 - font - 8;
        const isActive = active === i;
        return (
          <g key={i} className={`det${isActive ? " is-active" : ""}`}
            onMouseEnter={() => onActive?.(i)} onMouseLeave={() => onActive?.(null)} onClick={() => onActive?.(i)}>
            <title>{`${label} confidence`}</title>
            <rect className="box" x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="transparent" stroke={color}
              strokeWidth={isActive ? stroke * 2 : stroke} pointerEvents="all" />
            <rect x={x1} y={ty} width={tw} height={font + 8} fill={color} />
            <text x={x1 + 5} y={ty + font + 1} fontSize={font} fontWeight="700" fill="#0a0f1a">{label}</text>
          </g>
        );
      })}
    </svg>
  );
}
