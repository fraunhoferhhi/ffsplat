export const PLAY_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5 18 12 8 18.5V5.5Z" fill="currentColor" stroke-linejoin="round"/></svg>';
export const PAUSE_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5.5v13M15 5.5v13" stroke-width="2.6"/></svg>';
export const HIDE_UI_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3l18 18"/><path d="M10.6 6.2A9.8 9.8 0 0 1 12 6.1c5 0 9 4.4 9 5.9 0 .7-.9 2.2-2.4 3.5M6.5 7.9C4.4 9.2 3 10.9 3 12c0 1.5 4 5.9 9 5.9 1.5 0 2.9-.4 4.1-1"/><path d="M9.9 9.9a3 3 0 0 0 4.2 4.2"/></svg>';
export const SHOW_UI_ICON =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12s4-5.9 9-5.9 9 4.4 9 5.9-4 5.9-9 5.9S3 13.5 3 12Z"/><circle cx="12" cy="12" r="3"/></svg>';

export const createIconButton = (
  ariaLabel: string,
  title: string,
  icon: string,
): HTMLButtonElement => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "icon-button";
  button.setAttribute("aria-label", ariaLabel);
  button.title = title;
  button.innerHTML = icon;
  return button;
};

export const createExplorerButton = (hidden: boolean): HTMLButtonElement => {
  const button = createIconButton(
    "Container explorer",
    "Container explorer",
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z"/><path d="m4 7.5 8 4.5 8-4.5M12 12v9"/></svg>',
  );
  button.setAttribute("aria-expanded", "false");
  button.hidden = hidden;
  return button;
};
