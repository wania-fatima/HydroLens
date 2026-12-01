import { useEffect, useState } from "react";
import { fetchImageUrl } from "./api.js";

/** Load an authenticated image endpoint into an object URL (revoked on unmount). */
export function useAuthImage(path) {
  const [url, setUrl] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    if (!path) return undefined;
    let alive = true;
    let objectUrl = null;
    setUrl(null);
    setError(null);
    fetchImageUrl(path)
      .then((u) => {
        objectUrl = u;
        if (alive) setUrl(u);
        else URL.revokeObjectURL(u);
      })
      .catch((e) => alive && setError(e.message));
    return () => {
      alive = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path]);
  return { url, error };
}
