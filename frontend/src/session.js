// React hook over the session store in api.js.
import { useSyncExternalStore } from "react";
import { getSession, onSessionChange } from "./api.js";

export function useSession() {
  return useSyncExternalStore(onSessionChange, getSession);
}
