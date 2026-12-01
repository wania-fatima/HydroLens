// Mockup M7: Export and Report Manager (FR7.1-FR7.3).
import { ArrowLeft, CheckCircle2, FileJson, ImageDown, Loader2 } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { downloadFile } from "../api.js";
import { useAuthImage } from "../hooks.js";
import { useResult } from "./ResultPage.jsx";

function stem(name) {
  return (name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 80)) || "image";
}

export default function ExportPage() {
  const { id } = useParams();
  const { image, error, result } = useResult(id);
  const thumb = useAuthImage(image?.thumbnail_url);
  const [done, setDone] = useState("");
  const [fail, setFail] = useState("");
  const [busy, setBusy] = useState("");

  async function get(kind) {
    setBusy(kind);
    setDone("");
    setFail("");
    try {
      if (kind === "png") {
        await downloadFile(result.enhanced_image_url, `${stem(image.original_filename)}_enhanced.png`);
        setDone("Enhanced image downloaded as PNG.");
      } else {
        await downloadFile(`/api/v1/images/${id}/export`, `${stem(image.original_filename)}_detections.json`);
        setDone("Detection results downloaded as JSON.");
      }
    } catch (e) {
      setFail(e.message);
    } finally {
      setBusy("");
    }
  }

  if (error) return <><h1>Export</h1><p className="msg msg-error">{error}</p></>;
  if (!image) return <p className="muted"><Loader2 size={16} className="spin" /> Loading…</p>;
  if (!result) return <><h1>Export</h1><p className="msg msg-warn">This image has not been processed yet, so there is nothing to export.</p></>;

  return (
    <>
      <header className="page-head">
        <h1>Export</h1>
        <Link className="btn btn-dark" to={`/results/${id}`}><ArrowLeft size={16} /> Back to result</Link>
      </header>

      {/* FR7.1 selected image summary */}
      <section className="card export-summary">
        {thumb.url ? <img src={thumb.url} alt="" className="export-thumb" /> : <div className="export-thumb" />}
        <div>
          <h2>{image.original_filename}</h2>
          <p className="muted small">
            {result.width}×{result.height} px · {result.num_detections} detection{result.num_detections === 1 ? "" : "s"} ·
            model {result.model_version}
          </p>
        </div>
      </section>

      {done && <p className="msg msg-ok" role="status"><CheckCircle2 size={16} /> {done}</p>}
      {fail && <p className="msg msg-error" role="alert">{fail}</p>}

      <div className="export-grid">
        <section className="card export-option">
          <ImageDown size={28} className="accent" aria-hidden="true" />
          <h2>Enhanced image</h2>
          <p className="muted">PNG at full processed resolution ({result.width}×{result.height}).</p>
          <button className="btn btn-primary" onClick={() => get("png")} disabled={!!busy}>
            {busy === "png" ? <Loader2 size={16} className="spin" /> : <ImageDown size={16} />} Download PNG
          </button>
        </section>
        <section className="card export-option">
          <FileJson size={28} className="accent" aria-hidden="true" />
          <h2>Detection results</h2>
          <p className="muted">JSON with image details and every box, species label and confidence score.</p>
          <button className="btn btn-primary" onClick={() => get("json")} disabled={!!busy}>
            {busy === "json" ? <Loader2 size={16} className="spin" /> : <FileJson size={16} />} Download JSON
          </button>
        </section>
      </div>
      <p className="muted small">Box coordinates are pixels in the processed image (longest side 1024 px).</p>
    </>
  );
}
