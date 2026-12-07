import type { ViewerLifecycle } from "./viewer-lifecycle.js";

export const UI_IDLE_FADE_MS = 2600;

export interface ChromeVisibilityOptions {
  readonly lifecycle: ViewerLifecycle;
  readonly chromeRoot: HTMLElement;
  readonly actionBar: HTMLElement;
  readonly onHiddenChange?: (hidden: boolean) => void;
}

export interface ChromeVisibility {
  readonly hidden: boolean;
  toggle(): void;
  setHidden(hidden: boolean): void;
  destroy(): void;
}

export const createChromeVisibility = ({
  lifecycle,
  chromeRoot,
  actionBar,
  onHiddenChange,
}: ChromeVisibilityOptions): ChromeVisibility => {
  let hidden = false;
  let idleTimer: number | null = null;
  let lastPointerMoveAt: number | null = null;

  /**
   * Only a *visible* focus ring holds the cluster open. Plain `:focus` would
   * not do: clicking "hide interface" leaves focus on that button, so the very
   * click that enters hidden mode would suppress the fade forever.
   */
  const actionsHaveFocus = (): boolean => {
    const active = document.activeElement;
    if (!active || !actionBar.contains(active)) return false;
    return active.matches(":focus-visible");
  };

  /**
   * The pointer is chrome too: leaving it on screen over an otherwise bare
   * canvas defeats the point of hiding the UI. It rides the same idle state as
   * the buttons, so one countdown governs both.
   */
  const setCursorIdle = (idle: boolean): void => {
    document.documentElement.classList.toggle("ffsplat-ui-idle", idle);
  };

  const clearIdleTimer = (): void => {
    if (idleTimer === null) return;
    lifecycle.clearTimeout(idleTimer);
    idleTimer = null;
  };

  const armIdleTimer = (): void => {
    if (!hidden) return;
    clearIdleTimer();
    idleTimer = lifecycle.setTimeout(() => {
      idleTimer = null;
      if (!hidden || actionsHaveFocus()) return;
      actionBar.classList.add("is-idle-faded");
      setCursorIdle(true);
    }, UI_IDLE_FADE_MS);
  };

  const wake = (pointerMove = false): void => {
    if (!hidden) return;
    const faded = actionBar.classList.contains("is-idle-faded");
    if (pointerMove) {
      const now = lifecycle.now();
      // Pointer movement is noisy; keep the countdown stable until 200 ms pass.
      if (!faded && lastPointerMoveAt !== null && now - lastPointerMoveAt < 200)
        return;
      lastPointerMoveAt = now;
    }
    actionBar.classList.remove("is-idle-faded");
    setCursorIdle(false);
    armIdleTimer();
  };

  lifecycle.listen(window, "pointermove", () => wake(true), {
    passive: true,
  });
  lifecycle.listen(window, "pointerdown", () => wake(), { passive: true });
  lifecycle.listen(window, "keydown", () => wake());
  lifecycle.listen(window, "wheel", () => wake(), { passive: true });
  lifecycle.listen(window, "touchstart", () => wake(), { passive: true });
  lifecycle.listen(window, "focusin", (event) => {
    if (event.target && actionBar.contains(event.target as Node)) wake();
  });
  lifecycle.listen(window, "focusout", (event) => {
    if (event.target && actionBar.contains(event.target as Node))
      armIdleTimer();
  });

  const setHidden = (nextHidden: boolean): void => {
    if (hidden === nextHidden) return;
    hidden = nextHidden;
    chromeRoot.classList.toggle("is-ui-hidden", hidden);
    if (hidden) armIdleTimer();
    else {
      clearIdleTimer();
      actionBar.classList.remove("is-idle-faded");
      setCursorIdle(false);
      lastPointerMoveAt = null;
    }
    onHiddenChange?.(hidden);
  };

  return {
    get hidden(): boolean {
      return hidden;
    },
    toggle(): void {
      setHidden(!hidden);
    },
    setHidden,
    destroy(): void {
      const wasHidden = hidden;
      hidden = false;
      clearIdleTimer();
      actionBar.classList.remove("is-idle-faded");
      setCursorIdle(false);
      chromeRoot.classList.remove("is-ui-hidden");
      lastPointerMoveAt = null;
      if (wasHidden) onHiddenChange?.(false);
    },
  };
};
