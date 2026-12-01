// Mockup M3: Image Upload and Validation (FR3.1-FR3.11).
import { AlertTriangle, CloudUpload, Info, Loader2, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, uploadImage } from "../api.js";
import { useSession } from "../session.js";

export const MAX_MB = 10;
const TYPES = { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"] };
const MIN_SIDE = 32;
const STATUS_LABEL = {
  uploading: "Uploading", uploaded: "Ready", queued: "Queued", processing: "Processing",
  completed: "Completed", failed: "Failed",
};

function readDimensions(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
      URL.revokeObjectURL(url);
    };
    img.onerror = () => {
      resolve(null);
      URL.revokeObjectURL(url);
    };
    img.src = url;
  });
}

/** FR3.3: format, size and dimensions are checked in the browser before anything is sent. */
export async function validateFile(file) {
  const ext = file.name.toLowerCase().slice(file.name.lastIndexOf("."));
  const okType = TYPES[file.type]?.includes(ext);
  if (!okType) return `File ${file.name} is not supported. Please upload a JPEG or PNG image.`;
  if (file.size > MAX_MB * 1024 * 1024)
    return `File ${file.name} exceeds ${MAX_MB} MB. Please upload a smaller image.`;
  if (file.size === 0) return `File ${file.name} is empty. Please choose a valid JPEG or PNG image.`;
  const dim = await readDimensions(file);
  if (!dim) return `File ${file.name} is damaged or incomplete. Please upload a valid JPEG or PNG image.`;
  if (Math.min(dim.width, dim.height) < MIN_SIDE)
    return `File ${file.name} is too small (${dim.width}x${dim.height}). Please use an image at least ${MIN_SIDE} px on each side.`;
  return null;
}

function formatSize(bytes) {
  return bytes > 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.ceil(bytes / 1024)} KB`;
}

function GuestNotice({ quota }) {
  if (!quota || quota.unlimited) return null;
  const mins = quota.resets_in_seconds ? Math.max(1, Math.round(quota.resets_in_seconds / 60)) : null;
  const reset = mins && quota.used > 0 ? ` Resets in ${mins} min.` : "";
  return (
    <p className={`msg ${quota.remaining ? "msg-warn" : "msg-error"}`} role="status">
      <Info size={16} aria-hidden="true" />
      Guest limit: {quota.remaining} of {quota.limit} uploads left this hour.{reset}
    </p>
  );
}

export default function UploadPage() {
  const session = useSession();
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const cancelRef = useRef(null);
  const [errors, setErrors] = useState([]);
  const [item, setItem] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [quota, setQuota] = useState(null);

  const loadQuota = useCallback(() => {
    api("/uploads/quota").then(setQuota).catch(() => {});
  }, []);
  useEffect(loadQuota, [loadQuota, session?.role]);

  const update = (patch) => setItem((it) => (it ? { ...it, ...patch } : it));
  const addError = (msg) => setErrors((list) => [...list.filter((m) => m !== msg), msg]);

  async function discard(current = item) {
    if (!current) return;
    cancelRef.current?.();
    cancelRef.current = null;
    if (current.imageId && ["uploaded", "queued", "failed"].includes(current.status)) {
      await api(`/images/${current.imageId}`, { method: "DELETE" }).catch(() => {});
    }
    URL.revokeObjectURL(current.preview);
    setItem(null);
    loadQuota();
  }

  async function accept(files) {
    const file = files?.[0];
    if (!file) return;
    if (files.length > 1) addError("Only one image at a time here. Use Batch Processing for several images.");
    const problem = await validateFile(file);
    if (problem) return addError(problem);
    if (quota && !quota.unlimited && quota.remaining <= 0) {
      return addError("Guest limit reached for this hour. Create a free account for unlimited uploads.");
    }
    await discard();
    const preview = URL.createObjectURL(file);
    setItem({ file, preview, status: "uploading", percent: 0, secondsLeft: null });
    const { promise, abort } = uploadImage(file, (p) => update({ percent: p.percent, secondsLeft: p.secondsLeft }));
    cancelRef.current = abort;
    try {
      const img = await promise;
      update({ status: "uploaded", imageId: img.id, percent: 100 });
    } catch (e) {
      if (e.status !== -1) addError(e.message); // -1 = cancelled by the user
      URL.revokeObjectURL(preview);
      setItem(null);
    } finally {
      cancelRef.current = null;
      loadQuota();
    }
  }

  // Poll while the image waits in the queue or is being processed (FR3.11).
  useEffect(() => {
    if (!item?.imageId || !["queued", "processing"].includes(item.status)) return undefined;
    const t = setInterval(async () => {
      try {
        const img = await api(`/images/${item.imageId}`);
        if (img.status === "completed") navigate(`/results/${img.id}`); // FR3.10: show the dashboard
        else update({ status: img.status, queuePosition: img.queue_position, error: img.error_message });
      } catch (e) {
        update({ status: "failed", error: e.message });
      }
    }, 1000);
    return () => clearInterval(t);
  }, [item?.imageId, item?.status, navigate]);

  async function processImage() {
    try {
      const img = await api(`/images/${item.imageId}/process`, { method: "POST" });
      update({ status: img.status, queuePosition: img.queue_position, error: null });
    } catch (e) {
      addError(e.message);
    }
  }

  const onKey = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      inputRef.current?.click();
    }
  };

  const busy = item && ["uploading", "queued", "processing"].includes(item.status);
  return (
    <>
      <h1>Upload</h1>
      {errors.map((msg) => (
        <p key={msg} className="msg msg-error" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span className="grow">{msg}</span>
          <button className="icon-btn" aria-label="Dismiss" onClick={() => setErrors((l) => l.filter((m) => m !== msg))}>
            <X size={16} />
          </button>
        </p>
      ))}
      <GuestNotice quota={quota} />

      <div
        className={`dropzone${dragging ? " is-dragging" : ""}`}
        role="button"
        tabIndex={0}
        aria-label="Upload an underwater image: drag and drop, or press Enter to browse"
        onKeyDown={onKey}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); accept(e.dataTransfer.files); }}
      >
        <div className="dz-icon"><CloudUpload size={26} aria-hidden="true" /></div>
        <strong>Drag and drop your underwater image here</strong>
        <span className="muted">JPEG or PNG, up to {MAX_MB} MB per image</span>
        <span className="btn btn-dark">Browse Files</span>
        <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" hidden
          onChange={(e) => { accept(e.target.files); e.target.value = ""; }} />
      </div>

      {item && (
        <div className="file-card">
          <img src={item.preview} alt="" className="file-thumb" />
          <div className="file-main">
            <div className="file-title">
              <span className="file-name">{item.file.name}</span>
              <span className={`status status-${item.status}`}>{STATUS_LABEL[item.status]}</span>
              <span className="muted small">{formatSize(item.file.size)}</span>
            </div>
            {item.status === "uploading" && (
              <div className="progress-row">
                <div className="progress" role="progressbar" aria-valuenow={item.percent} aria-valuemin={0} aria-valuemax={100}>
                  <span style={{ width: `${item.percent}%` }} />
                </div>
                <small>{item.percent}%{item.secondsLeft != null ? ` · ${item.secondsLeft} s remaining` : ""}</small>
              </div>
            )}
            {item.status === "queued" && <small className="muted">Waiting in queue{item.queuePosition ? `: position ${item.queuePosition}` : ""}…</small>}
            {item.status === "processing" && <small className="muted"><Loader2 size={14} className="spin" /> Enhancing and detecting species…</small>}
            {item.status === "uploaded" && <small className="muted">Uploaded. Click Process Image to enhance it and detect species.</small>}
            {item.status === "failed" && <small className="field-error">{item.error}</small>}
          </div>
          {!["processing"].includes(item.status) && (
            <button className="icon-btn" aria-label={`Remove ${item.file.name}`} onClick={() => discard()}>
              <X size={18} />
            </button>
          )}
        </div>
      )}

      <div className="actions">
        <button className="btn btn-dark" disabled={!item || item.status === "processing"} onClick={() => discard()}>Cancel</button>
        <button className="btn btn-primary" disabled={!item || !["uploaded", "failed"].includes(item.status)} onClick={processImage}>
          {busy && item.status !== "uploading" ? <><Loader2 size={16} className="spin" /> Processing…</> : item?.status === "failed" ? "Retry" : "Process Image"}
        </button>
      </div>
    </>
  );
}
