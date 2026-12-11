// Mockup M2: Processing Result Dashboard (FR2.1-FR2.9).
// Extras: Detections / Before-After view switch, and list <-> box highlighting.
import { ArrowLeft, Clock, Download, Loader2, SplitSquareHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { api } from "../api.js";
import BeforeAfter from "../components/BeforeAfter.jsx";
import DetectionOverlay, { cap, pct } from "../components/DetectionOverlay.jsx";
import { SPECIES_COLORS } from "../constants.js";
import { useAuthImage } from "../hooks.js";
import { useSession } from "../session.js";

export function useResult(id) {
  const [image, setImage] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    setImage(null);
    api(`/images/${id}`).then(setImage).catch((e) => setError(e.message));
  }, [id]);
  return { image, error, result: image?.result };
}

export default function ResultPage() {
  const { id } = useParams();
  const location = useLocation();
  const isGuest = useSession()?.role === "guest";
  const { image, error, result } = useResult(id);
  const [view, setView] = useState("detections");
  const [active, setActive] = useState(null);
  const enhanced = useAuthImage(result?.enhanced_image_url);
  const original = useAuthImage(view === "compare" ? result?.original_image_url : null);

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

      {isGuest && (
        <p className="msg msg-warn keep-result" role="status">
          <Clock size={16} aria-hidden="true" />
          <span className="grow">Guest results are deleted after 24 hours. Create a free account to keep this result in
            your history.</span>
          <Link className="btn btn-primary btn-sm" to="/login" state={{ from: location.pathname }}>Keep this result</Link>
        </p>
      )}

      {/* FR2.6 summary cards */}
      <div className="stats">
        <div className="card stat"><span>Processing Time</span><b>{(result.processing_ms / 1000).toFixed(2)} s</b></div>
        <div className="card stat"><span>Detections</span><b>{result.num_detections}</b></div>
        <div className="card stat"><span>Average Confidence</span><b>{result.avg_confidence == null ? "–" : pct(result.avg_confidence)}</b></div>
      </div>

      <div className="result-grid">
        <section className="card">
          <div className="card-head">
            <h2>Enhanced Output</h2>
            <div className="segmented" role="tablist" aria-label="View">
              <button role="tab" aria-selected={view === "detections"} onClick={() => setView("detections")}>Detections</button>
              <button role="tab" aria-selected={view === "compare"} onClick={() => setView("compare")}>Before / After</button>
            </div>
          </div>
          {view === "compare" ? (
            enhanced.url && original.url ? (
              <BeforeAfter beforeUrl={original.url} afterUrl={enhanced.url} width={result.width} height={result.height} />
            ) : (
              <div className="result-frame" style={{ aspectRatio: `${result.width} / ${result.height}` }}>
                <div className="frame-loading">{original.error || <Loader2 className="spin" />}</div>
              </div>
            )
          ) : (
            <div className="result-frame" style={{ aspectRatio: `${result.width} / ${result.height}` }}>
              {enhanced.url ? (
                <>
                  <img src={enhanced.url} alt={`Enhanced version of ${image.original_filename}`} />
                  <DetectionOverlay width={result.width} height={result.height} detections={dets}
                    active={active} onActive={setActive} />
                </>
              ) : (
                <div className="frame-loading">{enhanced.error || <Loader2 className="spin" />}</div>
              )}
            </div>
          )}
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
                  <button className={`det-item${active === i ? " is-active" : ""}`} aria-pressed={active === i}
                    onMouseEnter={() => setActive(i)} onMouseLeave={() => setActive(null)}
                    onFocus={() => setActive(i)} onBlur={() => setActive(null)}
                    onClick={() => { setView("detections"); setActive(active === i ? null : i); }}>
                    <span className="dot" style={{ background: SPECIES_COLORS[d.class_name] }} />
                    <span className="grow">{cap(d.class_name)}</span>
                    <b>{pct(d.confidence)}</b>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </>
  );
}
