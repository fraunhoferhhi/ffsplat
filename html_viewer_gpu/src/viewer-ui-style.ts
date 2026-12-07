import { css } from "./shader-source.js";

export const VIEWER_UI_STYLE = css`
  :root {
    --ffsplat-size-thumb: 16px;
  }
  .ffsplat-chrome {
    position: absolute;
    inset: 0;
    z-index: 5;
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    grid-template-rows: auto minmax(0, 1fr) auto;
    gap: 16px;
    padding: max(16px, env(safe-area-inset-top))
      max(16px, env(safe-area-inset-right))
      max(16px, env(safe-area-inset-bottom))
      max(16px, env(safe-area-inset-left));
    pointer-events: none;
    color: #1a1a1a;
    font-family:
      Inter,
      -apple-system,
      BlinkMacSystemFont,
      "Segoe UI",
      Roboto,
      Helvetica,
      Arial,
      sans-serif;
    font-size: 13px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    box-sizing: border-box;
  }
  .ffsplat-chrome *,
  .ffsplat-chrome *::before,
  .ffsplat-chrome *::after {
    box-sizing: border-box;
  }
  .ffsplat-chrome > * {
    min-width: 0;
    pointer-events: auto;
  }
  .ffsplat-chrome > *:not(:has(> *:not([hidden]))) {
    display: none;
  }
  /* Region state is carried by the \`hidden\` attribute, and the UA rule that
     honours it is weaker than any author \`display\` declaration. One guard, so a
     later layout rule cannot silently resurrect a hidden widget. */
  .ffsplat-chrome [hidden] {
    display: none !important;
  }
  .ffsplat-chrome.is-ui-hidden > :not(.ffsplat-action-bar) {
    display: none;
  }

  /* --- Translucent light surfaces --- */
  .ffsplat-identity-bar,
  .ffsplat-action-bar,
  .ffsplat-stat-card,
  .ffsplat-breakdown-card,
  .ffsplat-compression-card,
  .ffsplat-controls-dock > button,
  .ffsplat-explorer-dock {
    background: rgba(255, 255, 255, 0.88);
    -webkit-backdrop-filter: blur(20px) saturate(180%);
    backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.8);
    box-shadow:
      0 8px 30px rgba(0, 0, 0, 0.08),
      0 2px 8px rgba(0, 0, 0, 0.04);
  }
  .ffsplat-identity-bar,
  .ffsplat-action-bar,
  .ffsplat-controls-dock > button {
    border-radius: 999px;
  }
  .ffsplat-stat-card,
  .ffsplat-breakdown-card,
  .ffsplat-compression-card,
  .ffsplat-explorer-dock {
    border-radius: 18px;
  }

  /* --- Global interactive states & focus rings --- */
  .ffsplat-chrome button:focus-visible,
  .ffsplat-chrome select:focus-visible,
  .ffsplat-chrome input:focus-visible,
  .ffsplat-menu-trigger:focus-visible {
    outline: 2px solid #0a6f62;
    outline-offset: 2px;
  }

  /* --- 1. Identity Bar (top-left) --- */
  .ffsplat-identity-bar {
    grid-area: 1 / 1;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 14px;
    height: 44px;
    align-self: start;
  }
  .ffsplat-branding {
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 700;
    font-size: 14px;
    color: #0a6f62;
    letter-spacing: -0.01em;
  }
  .ffsplat-branding::before {
    content: "";
    display: inline-block;
    width: 18px;
    height: 18px;
    flex-shrink: 0;
    background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230A6F62' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z'/%3E%3Cpath d='m4 7.5 8 4.5 8-4.5M12 12v9'/%3E%3C/svg%3E")
      center/contain no-repeat;
  }
  .ffsplat-branding-mark {
    color: inherit;
    text-decoration: none;
  }
  .ffsplat-branding-subtitle {
    font-weight: 400;
    font-size: 11px;
    color: rgba(26, 26, 26, 0.6);
    margin-left: 4px;
  }
  .ffsplat-identity-separator {
    color: #e7ebea;
    font-weight: 300;
    font-size: 16px;
    line-height: 1;
    user-select: none;
    display: none;
  }
  .ffsplat-identity-bar:has(.ffsplat-branding:not([hidden])):has(
      .ffsplat-scenes:not([hidden])
    )
    .ffsplat-identity-separator {
    display: inline-block;
  }
  .ffsplat-scenes,
  .ffsplat-scene-rows {
    display: contents;
  }
  .ffsplat-menu {
    position: relative;
  }
  .ffsplat-menu-trigger {
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 4px 8px;
    background: transparent;
    border: none;
    border-radius: 6px;
    font-family: inherit;
    font-size: 13px;
    font-weight: 500;
    color: #1a1a1a;
    cursor: pointer;
    list-style: none;
    white-space: nowrap;
    transition:
      background 150ms ease,
      color 150ms ease;
  }
  .ffsplat-menu-trigger::-webkit-details-marker {
    display: none;
  }
  .ffsplat-menu-trigger:hover {
    background: rgba(10, 111, 98, 0.08);
    color: #0a6f62;
  }
  .ffsplat-menu-trigger span[aria-hidden="true"] {
    color: #0a6f62;
    font-size: 11px;
    margin-left: 2px;
  }
  .ffsplat-menu-panel {
    position: absolute;
    top: calc(100% + 8px);
    left: 0;
    z-index: 20;
    min-width: max-content;
    padding: 10px;
    background: rgba(255, 255, 255, 0.95);
    -webkit-backdrop-filter: blur(20px);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-radius: 14px;
    box-shadow:
      0 12px 36px rgba(0, 0, 0, 0.12),
      0 4px 12px rgba(0, 0, 0, 0.06);
  }
  .ffsplat-scene-row {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .ffsplat-scene-row-label {
    font-size: 11px;
    font-weight: 600;
    color: rgba(26, 26, 26, 0.5);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .ffsplat-scene-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .ffsplat-scene-pill {
    padding: 6px 14px;
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #e7ebea;
    border-radius: 999px;
    font-family: inherit;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    transition:
      background 150ms ease,
      color 150ms ease,
      border-color 150ms ease;
  }
  .ffsplat-scene-pill:hover {
    background: rgba(10, 111, 98, 0.06);
    border-color: #6ec6b1;
    color: #0a6f62;
  }
  .ffsplat-scene-pill.is-active,
  .ffsplat-scene-pill[aria-pressed="true"] {
    background: #0a6f62;
    color: #ffffff;
    border-color: #0a6f62;
    font-weight: 600;
  }

  /* --- 2. Action Bar (top-right) --- */
  .ffsplat-action-bar {
    grid-area: 1 / 3;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 4px;
    padding: 4px 8px;
    height: 52px;
    align-self: start;
    opacity: 1;
    transition: opacity 400ms ease;
  }
  .ffsplat-action-bar.is-idle-faded {
    opacity: 0;
    pointer-events: none;
  }
  .icon-button {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 3px;
    min-width: 52px;
    height: 44px;
    padding: 4px 6px;
    background: transparent;
    border: none;
    border-radius: 10px;
    color: #1a1a1a;
    cursor: pointer;
    transition:
      background 150ms ease,
      color 150ms ease;
  }
  .icon-button:hover,
  .icon-button.is-active,
  .icon-button[aria-pressed="true"] {
    background: rgba(10, 111, 98, 0.08);
    color: #0a6f62;
  }
  .icon-button svg {
    width: 18px;
    height: 18px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  .ffsplat-action-label {
    font-size: 10px;
    font-weight: 500;
    color: currentColor;
    white-space: nowrap;
  }
  .ffsplat-showcase-progress-track {
    align-self: center;
    width: 64px;
    height: 4px;
    background: #e7ebea;
    border-radius: 999px;
    overflow: hidden;
  }
  .ffsplat-showcase-progress-bar {
    width: 0;
    height: 100%;
    background: #0a6f62;
    border-radius: inherit;
  }

  /* --- 3. Stat Card (center-left hero) --- */
  .ffsplat-stat-card {
    grid-area: 2 / 1;
    align-self: center;
    padding: 20px 22px;
    min-width: 230px;
    width: min(280px, 28vw);
  }
  .ffsplat-info {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .ffsplat-stat-eyebrow {
    font-size: 13px;
    font-weight: 500;
    color: rgba(26, 26, 26, 0.55);
  }
  .container-size {
    justify-self: start;
    font-family: inherit;
    font-size: 46px;
    font-weight: 700;
    line-height: 1.05;
    color: #0a6f62;
    letter-spacing: -0.03em;
    background: transparent;
    border: none;
    padding: 0;
    margin: 0;
    text-align: left;
    cursor: default;
    font-variant-numeric: tabular-nums;
    transition: color 150ms ease;
  }
  .container-size:hover {
    color: #2ca58d;
    cursor: pointer;
  }
  .ffsplat-splat-count {
    font-size: 15px;
    font-weight: 500;
    color: #1a1a1a;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
  }
  .ffsplat-bits-per-splat {
    font-size: 14px;
    font-weight: 600;
    color: #0a6f62;
    font-variant-numeric: tabular-nums;
  }
  .ffsplat-info hr {
    border: none;
    border-top: 1px solid #e7ebea;
    margin: 10px 0 6px 0;
  }
  .ffsplat-stat-chips {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 2px;
  }
  .ffsplat-fps,
  .ffsplat-backend-chip {
    display: inline-flex;
    align-items: center;
    padding: 5px 12px;
    background: #e7ebea;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    color: #1a1a1a;
    font-variant-numeric: tabular-nums;
  }
  .ffsplat-backend-note {
    max-width: 240px;
    margin-top: 8px;
    font-size: 11px;
    color: rgba(26, 26, 26, 0.6);
    line-height: 1.35;
  }

  /* --- 4. Attribute Breakdown Card (center-right) --- */
  .ffsplat-breakdown-card {
    grid-area: 2 / 3;
    align-self: center;
    padding: 20px 22px;
    width: min(390px, 35vw);
    min-width: 310px;
  }
  .ffsplat-breakdown-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 15px;
    font-weight: 600;
    color: #0a6f62;
    margin-bottom: 12px;
  }
  .ffsplat-breakdown-head .icon-button {
    min-width: auto;
    height: auto;
    padding: 4px;
    background: transparent;
    border: none;
    border-radius: 6px;
    color: #0a6f62;
  }
  .ffsplat-breakdown-head .icon-button:hover {
    background: rgba(10, 111, 98, 0.08);
  }
  .ffsplat-attributes {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .ffsplat-attributes[hidden] {
    display: none !important;
  }
  .ffsplat-attribute-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 72px minmax(56px, auto) auto;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    color: #1a1a1a;
  }
  .ffsplat-attribute-row label {
    display: contents;
  }
  .ffsplat-progress-track {
    grid-column: 2;
    grid-row: 1;
    justify-self: start;
    width: 100%;
    max-width: 72px;
    height: 5px;
    background: #e7ebea;
    border-radius: 999px;
    overflow: hidden;
  }
  .ffsplat-progress-track.is-idle {
    visibility: hidden;
    opacity: 0;
  }
  .ffsplat-progress-bar {
    height: 100%;
    background: #0a6f62;
    border-radius: inherit;
    transition: width 200ms ease;
  }
  .ffsplat-attribute-size {
    grid-column: 3;
    grid-row: 1;
    justify-self: end;
    font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco,
      Consolas, "Liberation Mono", "Courier New", monospace;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    color: #1a1a1a;
    white-space: nowrap;
  }
  .ffsplat-attribute-row button[role="switch"] {
    grid-column: 4;
    grid-row: 1;
    position: relative;
    width: 28px;
    height: 16px;
    min-height: 16px;
    padding: 0;
    border-radius: 999px;
    border: none;
    background: #d1d5d4;
    cursor: pointer;
    transition: background 200ms ease;
    flex-shrink: 0;
  }
  .ffsplat-attribute-row button[role="switch"]::after {
    content: "";
    position: absolute;
    top: 2px;
    left: 2px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #ffffff;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
    transition: transform 200ms ease;
  }
  .ffsplat-attribute-row button[role="switch"].is-active,
  .ffsplat-attribute-row button[role="switch"][aria-checked="true"] {
    background: #0a6f62;
  }
  .ffsplat-attribute-row button[role="switch"].is-active::after,
  .ffsplat-attribute-row button[role="switch"][aria-checked="true"]::after {
    transform: translateX(12px);
  }
  .ffsplat-attribute-row button[role="switch"]:disabled,
  .ffsplat-attribute-row button[role="switch"].is-fixed {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .ffsplat-breakdown-total {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-top: 14px;
    margin-top: 4px;
    border-top: 1px solid #e7ebea;
    font-size: 14px;
    font-weight: 600;
    color: #0a6f62;
  }
  .ffsplat-breakdown-total span {
    font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco,
      Consolas, "Liberation Mono", "Courier New", monospace;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
  }
  .ffsplat-attributes-action {
    align-self: center;
    padding: 6px 12px;
    background: transparent;
    border: 1px solid #e7ebea;
    border-radius: 8px;
    font-family: inherit;
    font-size: 12px;
    font-weight: 500;
    color: rgba(26, 26, 26, 0.7);
    cursor: pointer;
    margin-top: 4px;
    transition:
      background 150ms ease,
      color 150ms ease,
      border-color 150ms ease;
  }
  .ffsplat-attributes-action:hover {
    background: rgba(10, 111, 98, 0.06);
    border-color: #6ec6b1;
    color: #0a6f62;
  }

  /* --- 5. Compression Level Card (bottom-left) --- */
  .ffsplat-compression-card {
    grid-area: 3 / 1;
    align-self: end;
    padding: 16px 20px;
    width: min(430px, 45vw);
    min-width: 300px;
  }
  .ffsplat-scene-sizes {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .ffsplat-size-label {
    font-size: 12px;
    font-weight: 500;
    color: rgba(26, 26, 26, 0.55);
  }
  .ffsplat-size-slider {
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 20px;
    background: transparent;
    cursor: pointer;
    margin: 0;
    padding: 0;
    position: relative;
    z-index: 2;
  }
  .ffsplat-size-slider::-webkit-slider-runnable-track {
    height: 2px;
    background: #e7ebea;
    border-radius: 999px;
  }
  .ffsplat-size-slider::-moz-range-track {
    height: 2px;
    background: #e7ebea;
    border-radius: 999px;
  }
  .ffsplat-size-slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: var(--ffsplat-size-thumb, 16px);
    height: var(--ffsplat-size-thumb, 16px);
    border-radius: 50%;
    background: #0a6f62;
    border: 2px solid #ffffff;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.2);
    cursor: pointer;
    margin-top: -7px;
  }
  .ffsplat-size-slider::-moz-range-thumb {
    width: var(--ffsplat-size-thumb, 16px);
    height: var(--ffsplat-size-thumb, 16px);
    border-radius: 50%;
    background: #0a6f62;
    border: 2px solid #ffffff;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.2);
    cursor: pointer;
  }
  .ffsplat-size-ticks {
    position: relative;
    width: 100%;
    height: 28px;
    margin-top: -14px;
    pointer-events: none;
  }
  .ffsplat-size-tick {
    position: absolute;
    left: calc(
      var(--ffsplat-size-thumb, 16px) / 2 +
        (100% - var(--ffsplat-size-thumb, 16px)) *
        var(--ffsplat-tick-fraction, 0)
    );
    transform: translateX(-50%);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 500;
    color: rgba(26, 26, 26, 0.55);
  }
  .ffsplat-size-tick::before {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #c4ccc9;
    transition:
      background 150ms ease,
      transform 150ms ease;
  }
  .ffsplat-size-tick.is-active {
    font-weight: 700;
    color: #0a6f62;
  }
  .ffsplat-size-tick.is-active::before {
    background: #0a6f62;
    transform: scale(1.25);
  }

  /* --- 6. Controls Dock (bottom-right) --- */
  .ffsplat-controls-dock {
    position: relative;
    grid-area: 3 / 3;
    align-self: end;
    justify-self: end;
  }
  .ffsplat-controls-dock > button {
    display: flex;
    flex-direction: row;
    align-items: center;
    gap: 6px;
    padding: 8px 16px;
    border-radius: 999px;
    color: #1a1a1a;
    font-family: inherit;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition:
      background 150ms ease,
      color 150ms ease;
  }
  .ffsplat-controls-dock > button:hover,
  .ffsplat-controls-dock > button[aria-expanded="true"] {
    background: #ffffff;
    color: #0a6f62;
  }
  .ffsplat-controls-dock > button svg {
    width: 18px;
    height: 18px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  .ffsplat-advanced {
    position: absolute;
    right: 0;
    bottom: calc(100% + 12px);
    z-index: 20;
    display: flex;
    flex-direction: column;
    gap: 14px;
    width: min(360px, calc(100vw - 32px));
    max-height: min(75vh, 600px);
    padding: 18px;
    overflow-y: auto;
    background: rgba(255, 255, 255, 0.95);
    -webkit-backdrop-filter: blur(24px);
    backdrop-filter: blur(24px);
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-radius: 18px;
    box-shadow:
      0 16px 40px rgba(0, 0, 0, 0.12),
      0 4px 12px rgba(0, 0, 0, 0.06);
    color: #1a1a1a;
  }
  .ffsplat-advanced[hidden] {
    display: none !important;
  }
  .ffsplat-advanced-heading {
    font-size: 15px;
    font-weight: 700;
    color: #0a6f62;
    margin-bottom: 2px;
  }
  .ffsplat-advanced-group {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .ffsplat-advanced-group-heading {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    font-size: 13px;
    font-weight: 600;
    color: #1a1a1a;
  }
  .ffsplat-advanced-group-heading small,
  .ffsplat-setting-copy small {
    display: block;
    font-size: 11px;
    font-weight: 400;
    color: rgba(26, 26, 26, 0.55);
  }
  .ffsplat-setting {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 10px;
    padding: 2px 0;
  }
  .ffsplat-setting-copy {
    display: flex;
    flex-direction: column;
  }
  .ffsplat-advanced select {
    padding: 6px 10px;
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #e7ebea;
    border-radius: 8px;
    font-family: inherit;
    font-size: 12px;
    cursor: pointer;
    transition: border-color 150ms ease;
  }
  .ffsplat-advanced select:hover {
    border-color: #6ec6b1;
  }
  .ffsplat-advanced-apply {
    padding: 8px 14px;
    background: #0a6f62;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    font-family: inherit;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 150ms ease;
  }
  .ffsplat-advanced-apply:hover:not(:disabled) {
    background: #2ca58d;
  }
  .ffsplat-advanced-apply:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .ffsplat-advanced-status {
    font-size: 11px;
    color: rgba(26, 26, 26, 0.65);
    padding: 2px 0;
  }
  .ffsplat-advanced-status.is-error {
    color: #d9381e;
  }
  .ffsplat-setting.is-unavailable {
    opacity: 0.5;
  }
  .ffsplat-camera-group button {
    padding: 6px 10px;
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #e7ebea;
    border-radius: 8px;
    font-family: inherit;
    font-size: 12px;
    cursor: pointer;
    transition:
      background 150ms ease,
      color 150ms ease;
  }
  .ffsplat-camera-group button:hover {
    background: rgba(10, 111, 98, 0.06);
    border-color: #6ec6b1;
    color: #0a6f62;
  }

  /* --- 7. Container Explorer Dock (center column) --- */
  .ffsplat-explorer-dock {
    grid-area: 1 / 2 / 4 / 3;
    align-self: stretch;
    min-height: 0;
    overflow-x: hidden;
    overflow-y: auto;
    overscroll-behavior: contain;
    scrollbar-gutter: stable;
    padding: 14px;
  }
  .ffsplat-explorer-dock > .ffsplat-explorer-hosted {
    width: 100%;
    max-width: none;
    min-width: 0;
    box-sizing: border-box;
    height: auto;
    min-height: 0;
    max-height: none;
    overflow: visible;
  }
  .ffsplat-explorer-dock > .ffsplat-explorer-hosted .ffsplat-explorer-wall {
    height: auto;
    min-height: 0;
    max-height: none;
    overflow: visible;
  }
  .ffsplat-explorer-dock > .ffsplat-explorer-hosted .ffsplat-explorer-status {
    display: grid;
    min-height: 80px;
    padding: 24px;
    color: #1a1a1a;
    place-items: center;
    text-align: center;
  }
  .ffsplat-explorer-dock
    > .ffsplat-explorer-hosted
    .ffsplat-explorer-status.is-error {
    color: #d9381e;
  }

  /* --- Cursor Idle --- */
  html.ffsplat-ui-idle,
  html.ffsplat-ui-idle * {
    cursor: none !important;
  }

  /* --- Responsive Layout --- */
  @media (max-width: 700px) {
    .ffsplat-chrome {
      gap: 8px;
      padding: max(8px, env(safe-area-inset-top))
        max(8px, env(safe-area-inset-right))
        max(8px, env(safe-area-inset-bottom))
        max(8px, env(safe-area-inset-left));
    }
    .ffsplat-stat-card {
      width: min(260px, 46vw);
      padding: 14px 16px;
    }
    .ffsplat-breakdown-card {
      width: min(320px, 48vw);
      padding: 14px 16px;
    }
    .ffsplat-compression-card {
      width: min(360px, 50vw);
      padding: 12px 14px;
    }
    .ffsplat-action-label {
      display: none;
    }
    .icon-button {
      min-width: 44px;
      min-height: 44px;
    }
    .ffsplat-identity-separator {
      display: none !important;
    }
  }

  /* --- Reduced Motion --- */
  @media (prefers-reduced-motion: reduce) {
    .ffsplat-chrome *,
    .ffsplat-chrome *::before,
    .ffsplat-chrome *::after {
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.01ms !important;
      scroll-behavior: auto !important;
    }
  }
`;
