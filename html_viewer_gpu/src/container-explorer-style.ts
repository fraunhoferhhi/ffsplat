// The plane wall is shared by the standalone two-pane explorer and the
// lazily-mounted settings-pane explorer. Keeping one stylesheet prevents the two views from
// drifting as the panel evolves.
//
// The hosted panel mounts into a page we do not control, so the wall resets the
// properties a page-level `canvas { ... }` rule is likely to set. The
// standalone viewer template styles every canvas `position:fixed;inset:0` to
// fill the window, which without the reset turns each plane preview into its
// own viewport-sized layer and leaves only the last one visible.
export const CONTAINER_EXPLORER_STYLE = `
.ffsplat-explorer{position:relative;display:grid;grid-template-columns:minmax(0,1.2fr) minmax(320px,1fr);height:100%;min-height:520px;overflow:hidden;color:#eef2f6;background:#090c11;border:1px solid rgba(255,255,255,.16);border-radius:18px;font:500 12px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace}
.ffsplat-explorer-viewer{position:relative;min-width:0;background:#000}
.ffsplat-explorer-wall{display:grid;grid-template-columns:minmax(0,1fr);align-content:start;gap:12px;padding:14px;overflow:auto;overscroll-behavior:contain;background:linear-gradient(145deg,rgba(20,25,34,.96),rgba(7,10,15,.96))}
.ffsplat-explorer-readout{position:sticky;top:0;grid-column:1/-1;z-index:3;padding:9px 11px;color:#fff;background:rgba(8,11,16,.72);border:1px solid rgba(255,255,255,.18);border-radius:10px;box-shadow:0 8px 24px rgba(0,0,0,.24);backdrop-filter:blur(10px)}
.ffsplat-explorer-group{grid-column:1/-1;margin:6px 0 -2px;padding:8px 3px 2px;color:#ffb37c;border-top:1px solid rgba(255,157,99,.38);font-size:10px;letter-spacing:.08em;text-transform:uppercase}
.ffsplat-explorer-codebook{position:relative;display:grid;grid-column:1/-1;grid-template-columns:minmax(0,1fr);grid-template-areas:"heading" "labels" "lookup";gap:8px;padding:10px;border:1px solid rgba(255,157,99,.42);border-radius:14px;background:linear-gradient(135deg,rgba(255,157,99,.08),rgba(255,255,255,.035));box-shadow:inset 0 0 0 1px rgba(255,255,255,.035)}
.ffsplat-explorer-codebook-heading{grid-area:heading;padding:1px 2px 2px;color:#ffb37c;font-size:10px;letter-spacing:.08em;text-transform:uppercase}
.ffsplat-explorer-codebook .is-sh-labels{grid-area:labels;border-color:rgba(255,157,99,.72)}
.ffsplat-explorer-codebook .is-sh-centroids{grid-area:lookup}
.ffsplat-explorer-codebook .is-sh-labels::before{content:"label + slice  →  marked in every tile";display:block;padding:7px 9px;color:#ffd1b3;background:rgba(255,157,99,.13);border-bottom:1px solid rgba(255,157,99,.45);font-size:9px;text-align:center;text-transform:uppercase}
.ffsplat-explorer-codebook-connector{position:absolute;inset:0;z-index:2;width:100%;height:100%;overflow:visible;pointer-events:none}
.ffsplat-explorer-codebook-connector path{fill:none;stroke:#ffb37c;stroke-width:1.5;stroke-linecap:round;stroke-dasharray:4 3;vector-effect:non-scaling-stroke;filter:drop-shadow(0 0 2px rgba(0,0,0,.9))}
.ffsplat-explorer-plane{position:relative;min-width:0;background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.14);border-radius:11px}
.ffsplat-explorer-plane-heading{display:flex;align-items:center;gap:9px;padding:9px 10px 2px;color:#f3f6f8}
.ffsplat-explorer-plane-number{color:#ff9d63;font-size:10px}
.ffsplat-explorer-plane-label{font-weight:700}
.ffsplat-explorer-plane-subtitle{padding:2px 10px;color:#b4bfcc;font-size:11px}
.ffsplat-explorer-plane-source{padding:2px 10px 8px;color:#788697;font-size:10px;overflow-wrap:anywhere}
.ffsplat-explorer-wall canvas{position:static;inset:auto;max-width:100%;transform:none}
.ffsplat-explorer-plane canvas{display:block;width:100%;height:auto;image-rendering:pixelated;cursor:crosshair;touch-action:none}
.ffsplat-explorer-label{display:flex;justify-content:space-between;gap:8px;padding:7px 9px;color:#cdd5df;border-top:1px solid rgba(255,255,255,.12)}
.ffsplat-explorer-value{display:flex;gap:10px;min-width:0;padding:5px 10px;color:#d9e1e8;border-top:1px solid rgba(255,255,255,.08)}
.ffsplat-explorer-value-label{flex:0 0 52px;color:#ffb37c;font-weight:700;text-transform:uppercase}
.ffsplat-explorer-value-text{min-width:0;color:#e9eef2;overflow-wrap:anywhere}
.ffsplat-explorer-swatch{display:inline-block;width:11px;height:11px;margin-right:5px;border:1px solid rgba(255,255,255,.5);border-radius:3px;vertical-align:-1px}
@media(max-width:760px){.ffsplat-explorer{grid-template-columns:1fr;grid-template-rows:minmax(340px,55vh) auto;height:auto}.ffsplat-explorer-wall{max-height:65vh}}
`;
