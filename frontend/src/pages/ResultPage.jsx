// Mockup M2: Processing Result Dashboard (FR2.1-FR2.9).
import { ArrowLeft, Download, Loader2, SplitSquareHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api.js";
import { SPECIES_COLORS } from "../constants.js";
import { useAuthImage } from "../hooks.js";

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const pct = (c) => `${Math.round(c * 100)}%`;

/** Boxes drawn in the image's own pixel space, so they line up at any display size (FR2.4, FR2.5). */
export function DetectionOverlay({ width, height, detections }) {
  const font = Math.max(14, Math.round(width / 55));
  return (
    <svg className="overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
      {detections.map((d, i) => {
        const { x1, y1, x2, y2 } = d.bbox;
        const color = SPECIES_COLORS[d.class_name];
        const label = `${cap(d.class_name)} ${pct(d.confidence)}`;
        const tw = label.length * font * 0.58 + 10;
        const ty = y1 - font - 8 < 0 ? y1 : y1 - font - 8;
        return (
          <g key={i}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={Math.max(2, width / 400)} />
            <rect x={x1} y={ty} width={tw} height={font + 8} fill={color} />
            <text x={x1 + 5} y={ty + font + 1} fontSize={font} fontWeight="700" fill="#0a0f1a">{label}</text>
          </g>
        );
      })}
    </svg>
  );
}

export default function ResultPage() {
  const { id } = useParams();
  const [image, setImage] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api(`/images/${id}`).then(setImage).catch((e) => setError(e.message));
  }, [id]);

  const result = image?.result;
  const { url: enhancedUrl, error: imgError } = useAuthImage(result?.enhanced_image_url);

  if (error) return <><h1>Result</h1><p className="msg msg-error">{error}</p></>;
  if (!image) return <p className="muted"><Loader2 size={16} className="spin" /> Loading result…</p>;
  if (!result) {
    return (
      <>
        <h1>Result</h1>
        <p className="msg msg-warn">This image is {image.status}. <Link to="/upload">Back to Upload</Link></p>
      </>
    );
  }

  const dets = [...result.detections].sort((a, b) => b.confidence - a.confidence);
  return (
    <>
      <header className="page-head">
        <div>
          <h1>Dashboard</h1>
          <p className="muted small">{image.original_filename} · {result.width}×{result.height} · model {result.model_version}</p>
        </div>
        <Link className="btn btn-dark" to="/upload"><ArrowLeft size={16} /> New image</Link>
      </header>

      {/* FR2.6 summary cards */}
      <div className="stats">
        <div className="card stat"><span>Processing Time</span><b>{(result.processing_ms / 1000).toFixed(2)} s</b></div>
        <div className="card stat"><span>Detections</span><b>{result.num_detections}</b></div>
        <div className="card stat"><span>Average Confidence</span><b>{result.avg_confidence == null ? "–" : pct(result.avg_confidence)}</b></div>
      </div>

      <div className="result-grid">
        <section className="card">
          <h2>Enhanced Output</h2>
          <div className="result-frame" style={{ aspectRatio: `${result.width} / ${result.height}` }}>
            {enhancedUrl ? (
              <>
                <img src={enhancedUrl} alt={`Enhanced version of ${image.original_filename}`} />
                <DetectionOverlay width={result.width} height={result.height} detections={dets} />
              </>
            ) : (
              <div className="frame-loading">{imgError || <Loader2 className="spin" />}</div>
            )}
          </div>
          <div className="actions left">
            <Link className="btn btn-outline" to={`/results/${id}/compare`}><SplitSquareHorizontal size={16} /> Compare</Link>
            <Link className="btn btn-primary" to={`/results/${id}/export`}><Download size={16} /> Export</Link>
          </div>
        </section>

        <section className="card">
          <h2>Detections</h2>
          {dets.length === 0 ? (
            <p className="empty">No marine species detected.</p>
          ) : (
            <ul className="det-list">
              {dets.map((d, i) => (
                <li key={i}>
                  <span className="dot" style={{ background: SPECIES_COLORS[d.class_name] }} />
                  <span className="grow">{cap(d.class_name)}</span>
                  <b>{pct(d.confidence)}</b>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </>
  );
}
