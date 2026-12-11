// Mockup M4: Batch Processing Manager (FR4.1-FR4.6).
//   /batch      name a batch, add images, Start Batch (files are uploaded one by one, then queued)
//   /batch/:id  live progress: summary cards, progress bar, queue table, View Results, species report
// Researchers only (FR4.1): Guests see what an account adds instead.
import { AlertTriangle, CloudUpload, Layers, Loader2, Play, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, uploadImage } from "../api.js";
import GuestUpsell from "../components/GuestUpsell.jsx";
import SpeciesSummary from "../components/SpeciesSummary.jsx";
import { useSession } from "../session.js";
import { MAX_MB, validateFile } from "./UploadPage.jsx";

const STATUS_LABEL = {
  pending: "Waiting", uploading: "Uploading", uploaded: "Uploaded", queued: "Queued", processing: "Processing",
  completed: "Completed", failed: "Failed",
};

function StatusBadge({ status }) {
  return <span className={`status status-${status === "pending" ? "uploaded" : status}`}>{STATUS_LABEL[status] || status}</span>;
}

function NewBatch() {
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const [name, setName] = useState("");
  const [files, setFiles] = useState([]); // {file, status, percent}
  const [rejected, setRejected] = useState([]); // {name, reason} FR4.2
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [recent, setRecent] = useState([]);

  useEffect(() => {
    api("/batches").then(setRecent).catch(() => {});
  }, []);

  async function add(list) {
    const ok = [];
    const bad = [];
    for (const f of list) {
      const problem = await validateFile(f); // FR3.3 per image; invalid ones never stop the batch
      if (problem) bad.push({ name: f.name, reason: problem });
      else ok.push({ file: f, status: "pending", percent: 0 });
    }
    setFiles((cur) => [...cur, ...ok]);
    setRejected((cur) => [...cur, ...bad]);
  }

  const setRow = (i, patch) => setFiles((cur) => cur.map((r, j) => (j === i ? { ...r, ...patch } : r)));

  async function start() {
    setError("");
    if (!name.trim()) return setError("Please give the batch a name, e.g. 'Reef survey, 12 May'.");
    if (!files.length) return setError("Please add at least one image to the batch.");
    setRunning(true);
    try {
      const batch = await api("/batches", { body: { name } });
      let uploaded = 0;
      for (let i = 0; i < files.length; i++) {
        setRow(i, { status: "uploading" });
        try {
          await uploadImage(files[i].file, (p) => setRow(i, { percent: p.percent }), { batchId: batch.id }).promise;
          setRow(i, { status: "uploaded", percent: 100 });
          uploaded++;
        } catch (e) {
          setRow(i, { status: "failed" });
          setRejected((cur) => [...cur, { name: files[i].file.name, reason: e.message }]);
        }
      }
      if (!uploaded) throw new Error("None of the images could be uploaded, so the batch was not started.");
      await api(`/batches/${batch.id}/start`, { method: "POST" });
      navigate(`/batch/${batch.id}`);
    } catch (e) {
      setError(e.message);
      setRunning(false);
    }
  }

  return (
    <>
      <h1>Batch Processing</h1>
      <div className="batch-grid">
        <section className="card">
          <div className="field">
            <label htmlFor="batch-name">Batch name</label>
            <input id="batch-name" value={name} maxLength={120} placeholder="e.g. Reef survey, site B"
              onChange={(e) => setName(e.target.value)} disabled={running} />
          </div>
          <div className={`dropzone compact${dragging ? " is-dragging" : ""}`} role="button" tabIndex={0}
            aria-label="Add images to the batch: drag and drop, or press Enter to browse"
            onClick={() => !running && inputRef.current?.click()}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), inputRef.current?.click())}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); if (!running) add([...e.dataTransfer.files]); }}>
            <div className="dz-icon"><CloudUpload size={22} aria-hidden="true" /></div>
            <strong>Add Images</strong>
            <span className="muted">JPEG or PNG, up to {MAX_MB} MB each. Select as many as you like.</span>
            <input ref={inputRef} type="file" multiple hidden accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={(e) => { add([...e.target.files]); e.target.value = ""; }} />
          </div>

          {rejected.length > 0 && (
            <div className="msg msg-error rejected" role="alert">
              <AlertTriangle size={16} aria-hidden="true" />
              <div className="grow">
                <b>{rejected.length} file{rejected.length > 1 ? "s" : ""} rejected</b>
                <ul>{rejected.map((r, i) => <li key={i}>{r.reason}</li>)}</ul>
              </div>
              <button className="icon-btn" aria-label="Dismiss" onClick={() => setRejected([])}><X size={16} /></button>
            </div>
          )}

          {files.length > 0 && (
            <ul className="batch-files">
              {files.map((r, i) => (
                <li key={i}>
                  <span className="file-name grow">{r.file.name}</span>
                  {r.status === "uploading" && <span className="mini-progress"><span style={{ width: `${r.percent}%` }} /></span>}
                  <StatusBadge status={r.status} />
                  {!running && (
                    <button className="icon-btn" aria-label={`Remove ${r.file.name}`} onClick={() => setFiles((cur) => cur.filter((_, j) => j !== i))}>
                      <X size={16} />
                    </button>
                  )}
                </li>
              ))}
            </ul>
          )}
          {error && <p className="msg msg-error" role="alert">{error}</p>}
          <div className="actions">
            <button className="btn btn-primary" onClick={start} disabled={running || !files.length}>
              {running ? <><Loader2 size={16} className="spin" /> Uploading…</> : <><Play size={16} /> Start Batch ({files.length})</>}
            </button>
          </div>
        </section>

        <section className="card">
          <h2><Layers size={18} aria-hidden="true" /> Recent batches</h2>
          {recent.length === 0 ? <p className="muted">No batches yet.</p> : (
            <ul className="recent-list">
              {recent.map((b) => (
                <li key={b.id}>
                  <Link to={`/batch/${b.id}`}>{b.name}</Link>
                  <span className="muted small">{b.counts.completed}/{b.counts.total} done · {b.percent_complete}%</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </>
  );
}

function BatchProgress({ id }) {
  const [batch, setBatch] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    let timer;
    const load = async () => {
      try {
        const b = await api(`/batches/${id}`);
        if (!alive) return;
        setBatch(b);
        const active = b.counts.queued + b.counts.processing > 0;
        timer = setTimeout(load, active ? 1500 : 10000); // FR4.3: live, no manual refresh
      } catch (e) {
        if (alive) setError(e.message);
      }
    };
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [id]);

  if (error) return <><h1>Batch</h1><p className="msg msg-error">{error}</p></>;
  if (!batch) return <p className="muted"><Loader2 size={16} className="spin" /> Loading batch…</p>;
  const c = batch.counts;
  const cards = [["Total", c.total], ["Done", c.completed], ["Processing", c.processing], ["Queued", c.queued], ["Failed", c.failed]];
  return (
    <>
      <header className="page-head">
        <div>
          <h1>{batch.name}</h1>
          <p className="muted small">Batch #{batch.id} · {new Date(batch.created_at).toLocaleString()}</p>
        </div>
        <Link className="btn btn-dark" to="/batch">New batch</Link>
      </header>
      <div className="stats five">
        {cards.map(([label, n]) => (
          <div key={label} className={`card stat${label === "Failed" && n ? " stat-bad" : ""}`}><span>{label}</span><b>{n}</b></div>
        ))}
      </div>
      <div className="card">
        <div className="progress-row">
          <div className="progress big" role="progressbar" aria-valuenow={batch.percent_complete} aria-valuemin={0} aria-valuemax={100}
            aria-label="Batch progress"><span style={{ width: `${batch.percent_complete}%` }} /></div>
          <b>{batch.percent_complete}%</b>
        </div>
        <table className="queue-table">
          <thead><tr><th>#</th><th>File</th><th>Status</th><th>Queue position</th><th /></tr></thead>
          <tbody>
            {batch.images.map((img, i) => (
              <tr key={img.id}>
                <td>{i + 1}</td>
                <td className="file-name">{img.original_filename}</td>
                <td>
                  <StatusBadge status={img.status} />
                  {img.status === "failed" && img.error_message && <div className="field-error small">{img.error_message}</div>}
                </td>
                <td>{img.queue_position ?? "–"}</td>
                <td>{img.status === "completed" && <Link className="btn btn-outline btn-sm" to={`/results/${img.id}`}>View Results</Link>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <SpeciesSummary summary={batch.summary} total={c.total} csvPath={`/api/v1/batches/${batch.id}/report.csv`}
        csvName={`hydrolens_${batch.name.replace(/[^A-Za-z0-9]+/g, "_")}_species.csv`} />
    </>
  );
}

export default function BatchPage() {
  const { id } = useParams();
  const session = useSession();
  if (session?.role === "guest") {
    return (
      <>
        <h1>Batch Processing</h1>
        <GuestUpsell title="Batch processing needs a free account">
          Guests can process single images on the Upload page. A Researcher account lets you name a batch of survey
          images, process them all in one go and download a species count report.
        </GuestUpsell>
      </>
    );
  }
  return id ? <BatchProgress id={id} /> : <NewBatch />;
}
