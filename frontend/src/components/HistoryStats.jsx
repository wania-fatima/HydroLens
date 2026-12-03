// Researcher Dashboard: what the history adds up to (level-up, approved 2026-12-03).
// Stat tiles, detections per species (horizontal bars, each named and counted so identity is never
// colour alone: the SRS species colours are fixed by UI-4), and images processed per day (one series,
// so no legend; hover or focus a day for its value). Both charts have a table view.
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api.js";
import { SPECIES_COLORS } from "../constants.js";
import { cap } from "./DetectionOverlay.jsx";

/** Clean axis ticks: 0..max in steps of 1, 2, 5, 10, ... (at most ~4 gridlines). */
export function niceTicks(max) {
  if (max <= 0) return [0, 1];
  const raw = max / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw && Number.isInteger(s)) || Math.ceil(raw);
  const top = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = 0; v <= top; v += step) ticks.push(v);
  return ticks;
}

function shortDate(iso) {
  return new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
}

function Tile({ label, value, hint }) {
  return (
    <section className="card stat">
      <span>{label}</span>
      <b>{value}</b>
      {hint && <small className="muted">{hint}</small>}
    </section>
  );
}

export function SpeciesBars({ species }) {
  const entries = Object.entries(species);
  const max = Math.max(1, ...entries.map(([, n]) => n));
  return (
    <ul className="sbars" aria-label="Detections per species">
      {entries.map(([name, n]) => (
        <li key={name}>
          <span className="sbars-name">{cap(name)}</span>
          <span className="sbars-track">
            {n > 0 && <span className="sbars-bar" style={{ width: `${(100 * n) / max}%`, background: SPECIES_COLORS[name] }} />}
            <span className="sbars-value">{n.toLocaleString()}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

export function ActivityChart({ daily }) {
  const [hover, setHover] = useState(null);
  const W = 720;
  const H = 200;
  const pad = { l: 34, r: 8, t: 10, b: 26 };
  const max = Math.max(0, ...daily.map((d) => d.count));
  const ticks = niceTicks(max);
  const top = ticks[ticks.length - 1];
  const band = (W - pad.l - pad.r) / daily.length;
  const barW = Math.min(24, band - 2); // <= 24px, and a 2px gap between neighbours
  const y = (v) => pad.t + (H - pad.t - pad.b) * (1 - v / top);
  const base = y(0);
  const every = Math.ceil(daily.length / 6); // ~6 date labels, never crowded

  return (
    <div className="activity">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Images processed per day, last ${daily.length} days`}
           onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="grid" />
            <text x={pad.l - 8} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">{t}</text>
          </g>
        ))}
        {daily.map((d, i) => {
          const x = pad.l + i * band + (band - barW) / 2;
          const h = base - y(d.count);
          const r = Math.min(4, h, barW / 2);
          return (
            <g key={d.date}>
              {d.count > 0 && (
                <path className={`col${hover === i ? " is-hover" : ""}`}
                      d={`M${x},${base} V${base - h + r} Q${x},${base - h} ${x + r},${base - h} H${x + barW - r} ` +
                         `Q${x + barW},${base - h} ${x + barW},${base - h + r} V${base} Z`} />
              )}
              {/* hit target: the whole day band, bigger than the mark */}
              <rect x={pad.l + i * band} y={pad.t} width={band} height={H - pad.t - pad.b} fill="transparent"
                    tabIndex={0} aria-label={`${shortDate(d.date)}: ${d.count} image${d.count === 1 ? "" : "s"}`}
                    onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
              {i % every === 0 && (
                <text x={pad.l + i * band + band / 2} y={H - 6} className="tick" textAnchor="middle">{shortDate(d.date)}</text>
              )}
            </g>
          );
        })}
        <line x1={pad.l} x2={W - pad.r} y1={base} y2={base} className="axis" />
      </svg>
      {hover !== null && (
        <div className="chart-tip" role="status"
             style={{ left: `${((pad.l + hover * band + band / 2) / W) * 100}%`, top: `${(y(daily[hover].count) / H) * 100}%` }}>
          <b>{daily[hover].count}</b> image{daily[hover].count === 1 ? "" : "s"}
          <small>{shortDate(daily[hover].date)}</small>
        </div>
      )}
    </div>
  );
}

export default function HistoryStats() {
  const [s, setS] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api("/history/stats").then(setS).catch((e) => setError(e.message));
  }, []);
  const active = useMemo(() => s?.daily.filter((d) => d.count > 0).length ?? 0, [s]);

  if (error) return <p className="msg msg-error">{error}</p>;
  if (!s) return <p className="muted">Loading your statistics…</p>;
  if (s.processed === 0) {
    return (
      <section className="card empty-history">
        <h2>Your statistics appear here</h2>
        <p className="muted">Process your first image to see detections per species and your activity.</p>
        <Link className="btn btn-primary" to="/upload">Upload an image</Link>
      </section>
    );
  }
  return (
    <>
      <div className="stats four">
        <Tile label="Images processed" value={s.processed.toLocaleString()} hint={`${s.completed} enhanced`} />
        <Tile label="Species detections" value={s.detections.toLocaleString()} />
        <Tile label="Average confidence" value={s.avg_confidence == null ? "–" : `${Math.round(s.avg_confidence * 100)}%`} />
        <Tile label="Failed" value={s.failed.toLocaleString()} hint={s.failed ? "retry from History" : "none"} />
      </div>
      <div className="dash-charts">
        <section className="card">
          <h2>Detections per species</h2>
          <SpeciesBars species={s.species} />
          <details className="table-view">
            <summary>Show as table</summary>
            <table className="queue-table">
              <thead><tr><th>Species</th><th>Detections</th></tr></thead>
              <tbody>{Object.entries(s.species).map(([k, n]) => <tr key={k}><td>{cap(k)}</td><td>{n}</td></tr>)}</tbody>
            </table>
          </details>
        </section>
        <section className="card">
          <h2>Images processed, last {s.days} days</h2>
          <p className="muted small">Active on {active} of {s.days} days.</p>
          <ActivityChart daily={s.daily} />
          <details className="table-view">
            <summary>Show as table</summary>
            <table className="queue-table">
              <thead><tr><th>Day</th><th>Images</th></tr></thead>
              <tbody>{s.daily.filter((d) => d.count > 0).map((d) => (
                <tr key={d.date}><td>{shortDate(d.date)}</td><td>{d.count}</td></tr>
              ))}</tbody>
            </table>
          </details>
        </section>
      </div>
    </>
  );
}
