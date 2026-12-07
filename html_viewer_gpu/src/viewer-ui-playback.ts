import { createIconButton, PLAY_ICON } from "./viewer-ui-icons.js";

export interface PlaybackControls {
  readonly playButton: HTMLButtonElement;
  readonly showcaseButton: HTMLButtonElement;
  readonly showcaseProgressTrack: HTMLDivElement;
  readonly showcaseProgressBar: HTMLDivElement;
  readonly resetButton: HTMLButtonElement;
}

/**
 * Two playback controls animate unrelated things: one runs this scene's
 * camera path, the other cycles through every scene. Scene playback belongs to
 * the page-native selector; camera playback stays with the render controls.
 */
export const createPlaybackControls = ({
  showcaseEnabled = true,
}: {
  readonly showcaseEnabled?: boolean;
}): PlaybackControls => {
  const button = (label: string, icon?: string): HTMLButtonElement => {
    const element = document.createElement("button");
    element.type = "button";
    element.setAttribute("aria-label", label);
    if (icon) {
      element.className = "icon-button";
      element.innerHTML = `${icon}<span class="ffsplat-action-label">Animate</span>`;
    } else element.textContent = label;
    return element;
  };
  const playButton = button("Animate camera", PLAY_ICON);
  const resetButton = button("Reset camera");
  const showcaseButton = createIconButton(
    "Play all scenes",
    "Play all scenes",
    PLAY_ICON,
  );
  showcaseButton.hidden = !showcaseEnabled;
  const showcaseProgressTrack = document.createElement("div");
  showcaseProgressTrack.className = "ffsplat-showcase-progress-track";
  showcaseProgressTrack.hidden = !showcaseEnabled;
  showcaseProgressTrack.setAttribute("role", "progressbar");
  showcaseProgressTrack.setAttribute("aria-label", "Time until next scene");
  showcaseProgressTrack.setAttribute("aria-valuemin", "0");
  showcaseProgressTrack.setAttribute("aria-valuemax", "100");
  showcaseProgressTrack.setAttribute("aria-valuenow", "0");
  const showcaseProgressBar = document.createElement("div");
  showcaseProgressBar.className = "ffsplat-showcase-progress-bar";
  showcaseProgressTrack.appendChild(showcaseProgressBar);
  return {
    playButton,
    showcaseButton,
    showcaseProgressTrack,
    showcaseProgressBar,
    resetButton,
  };
};
