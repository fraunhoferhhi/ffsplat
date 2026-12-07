# The web viewer

`ffsplat html` writes a web page that renders a SOG-XT scene in the visitor's browser, on WebGPU or, where that is
missing, WebGL2. The scene loads progressively: the mask and the coarse positions give a first frame, then position
detail, base color, opacity, scales, rotations and view-dependent color fade in one by one. A panel shows what each
attribute costs in bytes and lets you switch it off. It is the viewer on the
[KISS-GS project page](https://fraunhoferhhi.github.io/KISS-GS/), so try it there.

`ffsplat view` is a different tool: it renders with gsplat on your own GPU and reads every format ffsplat reads. Use it
for a quick look while you work, and `ffsplat html` to pass a scene on.

## Make a page

```bash
ffsplat html --input scene.sog-xt --output web/index.html              # a page and a folder for a web server
ffsplat html --input scene.sog-xt --output web/index.html --bundled    # one self-contained HTML file
```

`--input` is a `.sog-xt` file or a scene folder, for example a published KISS-GS scene. Without `--output` the page
lands next to the input, as `scene.html`.

The first command writes static files that any web server can host:

```text
web/index.html                        the page
web/index.js                          the viewer
web/index.sog-xt.assets/scene.json    the list of planes, with their sizes in bytes
web/index.sog-xt.assets/meta.json     the scene's meta.json
web/index.sog-xt.assets/*.webp        the nine planes, fetched one by one
```

**Opened from disk with a double click, this version only says "Failed to load the ffsplat viewer":** Chrome does not
load the viewer's script from a `file://` address. Serve the folder, for example with
`python -m http.server --directory web`, or use `--bundled`. The bundled page opens from disk and decodes the same nine
planes, which it carries inside the HTML file.

## Camera, orientation and look

By default the camera starts at `[2, 2, -2]` and looks at the origin, which rarely suits a real capture. Give the page
the dataset the scene was trained on, a COLMAP or Blender folder:

```bash
ffsplat html --input scene.sog-xt --output web/index.html --dataset-path 360_v2/garden
```

The page then centers the scene, stands it upright, starts at the first test view and gets a camera tour along the
capture poses. The tour plays when the page opens, until the visitor touches the scene, and again with "Animate
camera". `--no-camera-tour` leaves it out.

- `--background-color R G B` takes three floats from 0 to 1, not 0 to 255. The default is black.
- `--brand TEXT` puts your name on the page, `--brand-href` links it and `--brand-subtitle` adds a second line.
- The "Container explorer" button shows the nine images as they are stored and lets you pick a Gaussian in them.
- The `--no-...` options remove single controls: `ffsplat html --help` lists them.

## Many scenes on one page

```bash
ffsplat html --input results --multi-scene --output web/index.html --dataset-path-lookup TanksAndTemples=tandt_db/tandt
```

`--multi-scene` takes every SOG-XT scene below `--input` and gives the page a scene selector. A scene is named by its
path below `--input`, for example `S/TanksAndTemples-Truck`.

- `--dataset-path-lookup DATASET=PATH` (repeatable) replaces `--dataset-path`. The file name up to its first `-` is the
  dataset, the rest the scene folder below `PATH`, upper or lower case: `TanksAndTemples-Truck` finds
  `tandt_db/tandt/truck`. A scene that finds no folder keeps the default camera, without a message.
- If the first folder of every scene is a size (`XS`, `S`, `M`, `L`, ... or a number), the page groups the scenes by it
  and shows a size slider.
- `--scene-order SCENE` (repeatable) puts scenes first; the others follow alphabetically.
- `--dataset-background-lookup DATASET=R,G,B` sets the background per dataset.
- "Play all scenes" plays each scene's tour for 20 s and fades to the next; `--no-showcase` hides it.

## Embed it in your page

Put the page into an `<iframe>`. If your page draws its own controls, hide the viewer's: `--ui-mode` picks a preset,
`--ui-regions identity,scenes` a set of your own, and `--no-loading-indicator` leaves the loading progress to you.

| region        | what it holds                                       |
| ------------- | --------------------------------------------------- |
| `identity`    | the brand and its subtitle                          |
| `scenes`      | dataset buttons, scene buttons and scene selector   |
| `compression` | the size slider                                     |
| `breakdown`   | the attribute panel: bytes, bars and switches       |
| `explorer`    | the container explorer button                       |
| `settings`    | the rendering settings button and panel             |
| `stats`       | number of splats, file size and frames per second   |
| `playback`    | camera tour, "Play all scenes" and reset camera     |
| `viewport`    | the buttons to hide the interface and go fullscreen |

A page has only the regions it was built with: no `identity` without `--brand`, no `scenes` with a single scene. The
mode `standalone` (the default) shows all of them, `free-explore` shows `identity`, `scenes`, `compression`,
`breakdown`, `explorer` and `settings`, and `tour-step` shows `identity` only.

A host page on the same origin drives the viewer through its `Viewer` object:

```ts
// The viewer sets this after the iframe's load event, so poll for it.
const viewer = iframe.contentWindow.ffsplatViewers[0];
// Resolves when the first frame is on screen.
await viewer.ready;
viewer.ui.setMode("tour-step");
viewer.ui.setVisibleRegions(["identity", "scenes"]);
viewer.subscribe((state) => console.log(state.loading, state.error));
```

Camera, tour, scenes and attributes work the same way: see `Viewer` in `html_viewer_gpu/src/viewer-contracts.ts`.
`html_viewer_gpu/e2e/host-contract.spec.ts` runs every call the KISS-GS project page makes.

## URL options

The page reads options from its own address, for example `index.html?backend=webgl2&radiusClip=1`.

| option                              | effect                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------- |
| `backend=webgpu` / `backend=webgl2` | force a backend; the default is WebGPU, with WebGL2 as fallback           |
| `radiusClip=1`                      | cull splats smaller than one pixel; the default `0` keeps all             |
| `accumulation=unorm8`               | 8-bit accumulation on WebGPU instead of `float16`; WebGL2 is always 8-bit |
| `renderScale=0.5`                   | render at a fraction of the device resolution, from 0.25 to 1             |
| `present=complete`                  | hold the first frame until every attribute has arrived, at most 20 s      |
| `explorer=open`                     | start with the container explorer open                                    |
| `timing=1`                          | show the GPU time of each stage                                           |

The defaults give the best quality. On a slow device, `radiusClip=1`, `accumulation=unorm8` and a lower `renderScale`
buy speed. The first three options are also in the page's settings panel, which writes them into the address, so you
can share a tuned view.

## Build the viewer from source

The source is TypeScript in `html_viewer_gpu/`; the page template is `html_viewer_gpu/src/templates/index.writer.html`.
`ffsplat html` copies the built viewer from `src/ffsplat/html_viewer_gpu_assets/`. That folder is generated: edit the
source and rebuild. You need Node.js.

```bash
npm --prefix html_viewer_gpu ci    # once: the build and test dependencies
make build-html-viewers            # rebuild src/ffsplat/html_viewer_gpu_assets/
make test-js                       # tsc, eslint and vitest, a few seconds
make test-viewer                   # test-js, a check that the built viewer matches the source, Playwright
```

`make test-viewer` takes about 5 minutes. Its Playwright tests need Chrome and a GPU, and run on WebGPU and WebGL2
against pages made from the committed scene `tests/data/SyntheticNeRF-Chair-8k`. `make test-visual-parity` renders that
scene with gsplat, WebGPU and WebGL2 and writes a comparison to `outputs/visual-parity-chair-8k/index.html`.

Parts of the splat shaders and the WebGL2 sort worker are adapted from the PlayCanvas engine (MIT):
[html_viewer_gpu/THIRD_PARTY_NOTICES.md](html_viewer_gpu/THIRD_PARTY_NOTICES.md).
