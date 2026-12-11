// Species survey summary of a batch (FR4.7): count per species, how many images show it, and the
// CSV report (one row per image) for Excel or R.
import { FileSpreadsheet, Loader2 } from "lucide-react";
import { useState } from "react";
import { downloadFile } from "../api.js";
import { SPECIES_COLORS } from "../constants.js";
import { cap, pct } from "./DetectionOverlay.jsx";

export default function SpeciesSummary({ summary, csvPath, csvName, total }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const max = Math.max(1, ...Object.values(summary.species));

  async function download() {
    setBusy(true);
    setError("");
    try {
      await downloadFile(csvPath, csvName);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card species-summary">
      <div className="card-head">
        <h2>Species report</h2>
        <button className="btn btn-outline btn-sm" onClick={download} disabled={busy || !summary.images_completed}>
          {busy ? <Loader2 size={16} className="spin" /> : <FileSpreadsheet size={16} />} Download CSV
        </button>
      </div>
      <p className="muted small">
        {summary.detections} detection{summary.detections === 1 ? "" : "s"} in {summary.images_completed} of {total} images
        {summary.avg_confidence != null && <> · average confidence {pct(summary.avg_confidence)}</>}
      </p>
      <ul className="species-bars">
        {Object.entries(summary.species).map(([name, n]) => (
          <li key={name}>
            <span className="dot" style={{ background: SPECIES_COLORS[name] }} />
            <span className="species-name">{cap(name)}</span>
            <span className="bar"><span style={{ width: `${(100 * n) / max}%`, background: SPECIES_COLORS[name] }} /></span>
            <b>{n}</b>
            <span className="muted small">in {summary.images_with_species[name]} image{summary.images_with_species[name] === 1 ? "" : "s"}</span>
          </li>
        ))}
      </ul>
      {error && <p className="msg msg-error" role="alert">{error}</p>}
    </section>
  );
}
