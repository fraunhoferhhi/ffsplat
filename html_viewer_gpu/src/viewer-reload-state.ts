import type { Orbit } from "./backend-contracts.js";
import type { AttributeState } from "./viewer-contracts.js";

const RELOAD_STATE_KEY = "ffsplat:rendering-reload";

export interface ViewerReloadState {
  readonly path: string;
  readonly camera: Orbit & { readonly fov: number };
  readonly attributes: AttributeState;
}

export const saveViewerReloadState = (
  storage: Storage,
  state: ViewerReloadState,
): void => storage.setItem(RELOAD_STATE_KEY, JSON.stringify(state));

export const takeViewerReloadState = (
  storage: Storage,
  path: string,
): ViewerReloadState | null => {
  const serialized = storage.getItem(RELOAD_STATE_KEY);
  if (!serialized) return null;
  storage.removeItem(RELOAD_STATE_KEY);
  const state = JSON.parse(serialized) as ViewerReloadState;
  return state.path === path ? state : null;
};
