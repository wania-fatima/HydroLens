// React hooks over the session store in api.js.
import { useSyncExternalStore } from "react";
import { getState, subscribe } from "./api.js";

/** {ready, session}: ready is false until bootstrap() has restored the session. */
export function useAuthState() {
  return useSyncExternalStore(subscribe, getState);
}

export function useSession() {
  return useAuthState().session;
}
