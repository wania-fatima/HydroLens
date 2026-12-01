// Mockup M5: Results Comparison Viewer (FR5.1-FR5.4).
// One shared {scale, x, y} transform drives both panels, so zoom and pan stay in sync (FR5.2).
import { ArrowLeft, Loader2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import DetectionOverlay from "../components/DetectionOverlay.jsx";
import { SPECIES_COLORS } from "../constants.js";
import { useAuthImage } from "../hooks.js";
import { useResult } from "./ResultPage.jsx";

const MIN = 1;
const MAX = 8;
const IDENTITY = { scale: 1, x: 0, y: 0 };

/** Keep the image covering the viewport: no empty gaps when panning (pure, unit-tested). */
export function clampView(v, w, h) {
  const scale = Math.min(MAX, Math.max(MIN, v.scale));
  return {
    scale,
    x: Math.min(0, Math.max(w * (1 - scale), v.x)),
    y: Math.min(0, Math.max(h * (1 - scale), v.y)),
  };
}

/** Zoom by `factor` keeping the point (px, py) of the viewport fixed under the cursor. */
export function zoomAt(v, factor, px, py, w, h) {
  const scale = Math.min(MAX, Math.max(MIN, v.scale * factor));
  const k = scale / v.scale;
  return clampView({ scale, x: px - (px - v.x) * k, y: py - (py - v.y) * k }, w, h);
}

function Panel({ title, url, error, result, view, setView, withBoxes }) {
  const ref = useRef(null);
  const drag = useRef(null);
  const size = () => {
    const r = ref.current.getBoundingClientRect();
    return [r.width, r.height];
  };

  // Native, non-passive wheel listener: React's onWheel is passive, so it could not stop page scrolling.
  useEffect(() => {
    const el = ref.current;
    const onWheel = (e) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      setView((v) => zoomAt(v, e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top, r.width, r.height));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [setView]);
  const onPointerDown = (e) => {
    ref.current.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY };
  };
  const onPointerMove = (e) => {
    if (!drag.current) return;
    const [w, h] = size();
    const dx = e.clientX - drag.current.x;
    const dy = e.clientY - drag.current.y;
    drag.current = { x: e.clientX, y: e.clientY };
    setView((v) => clampView({ ...v, x: v.x + dx, y: v.y + dy }, w, h));
  };
  const onKeyDown = (e) => {
    const [w, h] = size();
    const step = 40;
    const moves = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    if (moves[e.key]) {
      e.preventDefault();
      setView((v) => clampView({ ...v, x: v.x + moves[e.key][0], y: v.y + moves[e.key][1] }, w, h));
    } else if (e.key === "+" || e.key === "=") setView((v) => zoomAt(v, 1.25, w / 2, h / 2, w, h));
    else if (e.key === "-") setView((v) => zoomAt(v, 1 / 1.25, w / 2, h / 2, w, h));
    else if (e.key === "0") setView(IDENTITY);
  };

  return (
    <section className="card compare-panel">
      <h2>{title}</h2>
      <div ref={ref} className="viewport" style={{ aspectRatio: `${result.width} / ${result.height}` }} tabIndex={0}
        aria-label={`${title} image. Scroll or press plus and minus to zoom, drag or use arrow keys to pan.`}
        onPointerDown={onPointerDown} onPointerMove={onPointerMove}
        onPointerUp={() => (drag.current = null)} onPointerCancel={() => (drag.current = null)} onKeyDown={onKeyDown}>
        {url ? (
          <div className="stage" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
            <img src={url} alt={title} draggable="false" />
            {withBoxes && <DetectionOverlay width={result.width} height={result.height} detections={result.detections} />}
          </div>
        ) : (
          <div className="frame-loading">{error || <Loader2 className="spin" />}</div>
        )}
      </div>
    </section>
  );
}

export default function ComparePage() {
  const { id } = useParams();
  const { image, error, result } = useResult(id);
  const [view, setViewRaw] = useState(IDENTITY);
  const setView = useCallback((fn) => setViewRaw((v) => (typeof fn === "function" ? fn(v) : fn)), []);
  const original = useAuthImage(result?.original_image_url);
  const enhanced = useAuthImage(result?.enhanced_image_url);
  const panelsRef = useRef(null);

  const zoomButton = (factor) => {
    const vp = panelsRef.current?.querySelector(".viewport");
    if (!vp) return;
    const { width: w, height: h } = vp.getBoundingClientRect();
    setView((v) => zoomAt(v, factor, w / 2, h / 2, w, h));
  };

  if (error) return <><h1>Compare</h1><p className="msg msg-error">{error}</p></>;
  if (!image) return <p className="muted"><Loader2 size={16} className="spin" /> Loading…</p>;
  if (!result) return <><h1>Compare</h1><p className="msg msg-warn">This image has not been processed yet.</p></>;

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Compare</h1>
          <p className="muted small">{image.original_filename}</p>
        </div>
        <div className="toolbar" role="toolbar" aria-label="Zoom">
          <button className="icon-btn boxed" onClick={() => zoomButton(1 / 1.25)} aria-label="Zoom out" disabled={view.scale <= MIN}><ZoomOut size={18} /></button>
          <span className="zoom-level" aria-live="polite">{Math.round(view.scale * 100)}%</span>
          <button className="icon-btn boxed" onClick={() => zoomButton(1.25)} aria-label="Zoom in" disabled={view.scale >= MAX}><ZoomIn size={18} /></button>
          <button className="icon-btn boxed" onClick={() => setView(IDENTITY)} aria-label="Reset zoom"><RotateCcw size={18} /></button>
          <Link className="btn btn-dark" to={`/results/${id}`}><ArrowLeft size={16} /> Back</Link>
        </div>
      </header>

      <div className="compare-grid" ref={panelsRef}>
        <Panel title="Original" url={original.url} error={original.error} result={result} view={view} setView={setView} />
        <Panel title="Enhanced" url={enhanced.url} error={enhanced.error} result={result} view={view} setView={setView} withBoxes />
      </div>

      {/* FR5.4 species legend */}
      <ul className="legend legend-row" aria-label="Species colours">
        {Object.entries(SPECIES_COLORS).map(([species, color]) => (
          <li key={species}><span className="swatch" style={{ background: color }} /> {species}</li>
        ))}
      </ul>
      <p className="muted small">Tip: scroll to zoom, drag to pan. Both images move together.</p>
    </>
  );
}
