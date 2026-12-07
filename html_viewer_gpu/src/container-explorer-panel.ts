import { currentDecoderFilenames } from "./scene-loader.js";
import type { DecodedSogXtSplats } from "./sog-xt-splats.js";
import type { DecodedTexture, SogXtMeta } from "./sog-xt-bundle.js";
import type { ScenePlaneName } from "./scene-manifest.js";
import { ATTRIBUTE_ROWS } from "./viewer-attributes.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";

export interface ExplorerPanelHost {
  readonly steerTo: (position: readonly number[], scale: number) => void;
  readonly select: (compactedIndex: number) => void;
  readonly clearSelection: () => void;
}
export interface ExplorerGridSelection {
  readonly u: number;
  readonly v: number;
  readonly gridIndex: number;
  readonly compactedIndex: number | null;
}
export interface ExplorerPanelData {
  readonly meta: SogXtMeta;
  readonly textures: ReadonlyMap<string, DecodedTexture>;
  readonly splats: DecodedSogXtSplats;
  readonly gridSide: number;
  readonly compactedByGrid: Int32Array;
}
export interface ExplorerPlane {
  readonly name: ScenePlaneName;
  readonly label: string;
  readonly subtitle: string;
  readonly filename: string;
  readonly image: HTMLCanvasElement;
  readonly canvas: HTMLCanvasElement;
  readonly card: HTMLElement;
  readonly synchronized: boolean;
}
export interface ExplorerPanel {
  readonly root: HTMLElement;
  destroy(): void;
}
const descriptions: Readonly<
  Record<
    ScenePlaneName,
    { readonly subtitle: string; readonly raw: readonly string[] }
  >
> = {
  mask: { subtitle: "one channel: active mask", raw: ["R"] },
  positionCoarse: {
    subtitle: "RGB high bytes of position",
    raw: ["R", "G", "B"],
  },
  positionDetail: {
    subtitle: "RGB low bytes of position",
    raw: ["R", "G", "B"],
  },
  baseColor: { subtitle: "RGB SH DC coefficients", raw: ["R", "G", "B"] },
  opacity: { subtitle: "one channel: opacity logit", raw: ["R"] },
  scales: { subtitle: "RGB log-scale coefficients", raw: ["R", "G", "B"] },
  rotations: {
    subtitle: "RGBA quaternion channels",
    raw: ["R", "G", "B", "A"],
  },
  shCentroids: {
    subtitle: "RGB SH-rest centroid codebook mosaic",
    raw: ["R", "G", "B"],
  },
  shLabels: {
    subtitle: "RG codebook label and slice per Gaussian",
    raw: ["R", "G"],
  },
};
const formatVector = (values: readonly number[]): string =>
  values.map((value) => Number(value).toPrecision(4)).join(", ");
const formatScalar = (value: number): string => Number(value).toPrecision(4);
const clampPixel = (value: number, size: number): number =>
  Math.min(size - 1, Math.max(0, value));
type PixelPoint = readonly [number, number];
const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
export type ShCentroidMosaicGeometry = Pick<
  SogXtMeta["shN"],
  "centroidSide" | "tileRows" | "tileCols"
>;
export const shCentroidLookupCoordinates = (
  geometry: ShCentroidMosaicGeometry,
  label: number,
  slice: number,
): readonly PixelPoint[] => {
  const points: PixelPoint[] = [];
  for (let tileRow = 0; tileRow < geometry.tileRows; tileRow += 1)
    for (let tileCol = 0; tileCol < geometry.tileCols; tileCol += 1)
      points.push([
        tileCol * geometry.centroidSide + label,
        tileRow * geometry.centroidSide + slice,
      ]);
  return points;
};
const textureCanvas = (texture: DecodedTexture): HTMLCanvasElement => {
  const canvas = document.createElement("canvas");
  canvas.width = texture.width;
  canvas.height = texture.height;
  canvas
    .getContext("2d")!
    .putImageData(
      new ImageData(
        new Uint8ClampedArray(texture.data!),
        texture.width,
        texture.height,
      ),
      0,
      0,
    );
  return canvas;
};
const valueRow = (
  kind: "raw" | "decoded",
): { readonly row: HTMLDivElement; readonly value: HTMLSpanElement } => {
  const row = document.createElement("div");
  row.className = `ffsplat-explorer-value ffsplat-explorer-value-${kind}`;
  const label = document.createElement("span");
  label.className = "ffsplat-explorer-value-label";
  label.textContent = kind;
  const value = document.createElement("span");
  value.className = "ffsplat-explorer-value-text";
  value.textContent = "-";
  row.append(label, value);
  return { row, value };
};
interface PlaneRecord extends ExplorerPlane {
  readonly texture: DecodedTexture;
  readonly rawValue: HTMLSpanElement;
  readonly decodedValue: HTMLSpanElement;
  readonly swatch: HTMLSpanElement | null;
}
interface GridHover {
  readonly gridPoint: readonly [number, number] | null;
  readonly gridIndex: number | null;
  readonly compactedIndex: number;
  readonly mosaicPoint: PixelPoint | null;
  readonly mosaicLookupPoints: readonly PixelPoint[];
}
type PlaneEntry = { readonly name: ScenePlaneName; readonly label: string };
const createPlane = (
  data: ExplorerPanelData,
  entry: PlaneEntry,
  index: number,
  filename: string,
): PlaneRecord => {
  const texture = data.textures.get(filename)!;
  const image = textureCanvas(texture);
  const canvas = document.createElement("canvas");
  canvas.width = texture.width;
  canvas.height = texture.height;
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", entry.label);
  canvas.style.aspectRatio = `${texture.width} / ${texture.height}`;
  canvas.dataset.filename = filename;
  const card = document.createElement("article");
  const synchronized =
    texture.width === data.gridSide && texture.height === data.gridSide;
  const classes = [
    "ffsplat-explorer-plane",
    ...(synchronized ? [] : ["is-mosaic"]),
    ...(entry.name === "shCentroids" ? ["is-sh-centroids"] : []),
    ...(entry.name === "shLabels" ? ["is-sh-labels"] : []),
  ];
  card.className = classes.join(" ");
  card.dataset.order = String(index + 1);
  card.dataset.label = entry.label;
  card.dataset.filename = filename;
  const heading = document.createElement("div");
  heading.className = "ffsplat-explorer-plane-heading";
  const number = document.createElement("span");
  number.className = "ffsplat-explorer-plane-number";
  number.textContent = String(index + 1).padStart(2, "0");
  const label = document.createElement("span");
  label.className = "ffsplat-explorer-plane-label";
  label.textContent = entry.label;
  heading.append(number, label);
  const subtitle = document.createElement("div");
  subtitle.className = "ffsplat-explorer-plane-subtitle";
  subtitle.textContent = descriptions[entry.name].subtitle;
  const source = document.createElement("div");
  source.className = "ffsplat-explorer-plane-source";
  source.textContent = `${filename} - ${texture.width} x ${texture.height}`;
  const raw = valueRow("raw");
  const decoded = valueRow("decoded");
  let swatch: HTMLSpanElement | null = null;
  if (entry.name === "baseColor") {
    swatch = document.createElement("span");
    swatch.className = "ffsplat-explorer-swatch";
    decoded.value.prepend(swatch);
  }
  card.append(heading, subtitle, source, canvas, raw.row, decoded.row);
  return {
    name: entry.name,
    label: entry.label,
    subtitle: descriptions[entry.name].subtitle,
    filename,
    image,
    canvas,
    card,
    synchronized,
    texture,
    rawValue: raw.value,
    decodedValue: decoded.value,
    swatch,
  };
};
const planeMarks = (
  plane: PlaneRecord,
  hover: GridHover,
): {
  readonly points: readonly PixelPoint[];
  readonly lookupPoints: readonly PixelPoint[];
} => {
  if (plane.name === "shCentroids") {
    if (hover.gridIndex === null)
      return {
        points: hover.mosaicPoint ? [hover.mosaicPoint] : [],
        lookupPoints: [],
      };
    return {
      points: hover.mosaicLookupPoints,
      lookupPoints: hover.mosaicLookupPoints,
    };
  }
  if (hover.gridIndex === null || !plane.synchronized)
    return { points: [], lookupPoints: [] };
  return { points: hover.gridPoint ? [hover.gridPoint] : [], lookupPoints: [] };
};
const rawValue = (
  plane: PlaneRecord,
  point: readonly [number, number],
): string => {
  const x = clampPixel(point[0], plane.texture.width);
  const y = clampPixel(point[1], plane.texture.height);
  const base = (y * plane.texture.width + x) * 4;
  return descriptions[plane.name].raw
    .map((label, index) => `${label}=${plane.texture.data![base + index]}`)
    .join(" ");
};
const redraw = (
  plane: PlaneRecord,
  points: readonly PixelPoint[],
  lookupPoints: readonly PixelPoint[],
): void => {
  const context = plane.canvas.getContext("2d")!;
  context.clearRect(0, 0, plane.canvas.width, plane.canvas.height);
  context.drawImage(plane.image, 0, 0);
  plane.canvas.dataset.crosshairU = points.length ? String(points[0][0]) : "";
  plane.canvas.dataset.crosshairV = points.length ? String(points[0][1]) : "";
  plane.canvas.dataset.lookupCount = String(lookupPoints.length);
  plane.canvas.dataset.lookupPoints = lookupPoints
    .map(([x, y]) => `${x},${y}`)
    .join(";");
  if (!points.length) return;
  const size = Math.max(
    3,
    Math.min(plane.canvas.width, plane.canvas.height) / 80,
  );
  context.save();
  context.strokeStyle = "#ff6f1f";
  context.lineWidth = Math.max(
    1,
    Math.min(plane.canvas.width, plane.canvas.height) / 256,
  );
  context.shadowColor = "#ff6f1f";
  context.shadowBlur = size;
  context.beginPath();
  for (const [x, y] of points) {
    context.moveTo(x + 0.5 - size, y + 0.5);
    context.lineTo(x + 0.5 + size, y + 0.5);
    context.moveTo(x + 0.5, y + 0.5 - size);
    context.lineTo(x + 0.5, y + 0.5 + size);
  }
  context.stroke();
  context.restore();
};
const clusterAt = (
  data: ExplorerPanelData,
  labels: DecodedTexture,
  gridIndex: number,
): {
  readonly label: number;
  readonly slice: number;
  readonly cluster: number;
} => {
  const base = gridIndex * 4;
  const label = labels.data![base];
  const slice = labels.data![base + 1];
  return { label, slice, cluster: slice * data.meta.shN.centroidSide + label };
};
const decodedValue = (
  data: ExplorerPanelData,
  plane: PlaneRecord,
  compactedIndex: number,
  cluster: ReturnType<typeof clusterAt>,
): string => {
  const base3 = compactedIndex * 3;
  switch (plane.name) {
    case "positionCoarse":
      return `world coarse ${formatVector(
        [0, 1, 2].map(
          (channel) =>
            data.splats.means[base3 + channel] -
            data.splats.positionDetailDelta[base3 + channel],
        ),
      )}`;
    case "positionDetail":
      return `offset ${formatVector(
        Array.from(data.splats.positionDetailDelta.slice(base3, base3 + 3)),
      )}; final ${formatVector(
        Array.from(data.splats.means.slice(base3, base3 + 3)),
      )}`;
    case "baseColor":
      return `sh0 ${formatVector(
        Array.from(data.splats.sh0.slice(base3, base3 + 3)),
      )} -> linear RGB ${formatVector(
        Array.from(data.splats.colors.slice(base3, base3 + 3)),
      )}`;
    case "opacity":
      return `logit ${formatScalar(
        data.splats.opacityLogits[compactedIndex],
      )} -> ${formatScalar(data.splats.opacities[compactedIndex])}`;
    case "scales":
      return `log ${formatVector(
        Array.from(data.splats.scalesLog.slice(base3, base3 + 3)),
      )} -> linear ${formatVector(
        Array.from(data.splats.scales.slice(base3, base3 + 3)),
      )}`;
    case "rotations":
      return `xyzw ${formatVector(
        Array.from(
          data.splats.quats.slice(compactedIndex * 4, compactedIndex * 4 + 4),
        ),
      )}`;
    case "shCentroids": {
      const stride = data.meta.shN.tileRows * data.meta.shN.tileCols * 3;
      return `cluster #${cluster.cluster}; shRest ${formatVector(
        Array.from(
          data.splats.shRest.slice(
            compactedIndex * stride,
            compactedIndex * stride + Math.min(9, stride),
          ),
        ),
      )}`;
    }
    case "mask":
      return "active";
    case "shLabels":
      return `cluster = ${cluster.slice} * ${data.meta.shN.centroidSide} + ${cluster.label} = ${cluster.cluster}`;
  }
};
export const createExplorerPanel = (
  data: ExplorerPanelData,
  host: ExplorerPanelHost,
  lifecycle: ViewerLifecycle,
): ExplorerPanel => {
  const filenames = currentDecoderFilenames(data.meta);
  const labels = data.textures.get(filenames.shLabels)!;
  const root = document.createElement("section");
  root.className = "ffsplat-explorer-wall";
  const readout = document.createElement("div");
  readout.className = "ffsplat-explorer-readout";
  readout.setAttribute("aria-live", "polite");
  readout.textContent = "Hover an attribute pixel";
  root.append(readout);
  const attributeEntries: readonly PlaneEntry[] = ATTRIBUTE_ROWS.map(
    ({ planes, label }) => ({ name: planes[0], label }),
  );
  const entries: readonly PlaneEntry[] = [
    ...attributeEntries,
    { name: "mask", label: "Active mask" },
    { name: "shLabels", label: "SH labels" },
  ];
  const codebookGroup = document.createElement("div");
  codebookGroup.className = "ffsplat-explorer-codebook";
  codebookGroup.dataset.relationship =
    "sh-labels-select-centroid-in-every-tile";
  const codebookHeading = document.createElement("div");
  codebookHeading.className = "ffsplat-explorer-codebook-heading";
  codebookHeading.textContent =
    "SH lookup - label (x) + slice (y) marks every coefficient tile";
  const planes = entries.map((entry, index) =>
    createPlane(data, entry, index, filenames[entry.name]),
  );
  const isCodebookPlane = (plane: PlaneRecord): boolean =>
    plane.name === "shCentroids" || plane.name === "shLabels";
  const firstCodebookIndex = planes.findIndex(isCodebookPlane);
  for (const [index, plane] of planes.entries()) {
    if (index === firstCodebookIndex) root.append(codebookGroup);
    if (isCodebookPlane(plane)) continue;
    if (index === attributeEntries.length) {
      const group = document.createElement("div");
      group.className = "ffsplat-explorer-group";
      group.textContent = "Always present - no attribute toggle";
      root.append(group);
    }
    root.append(plane.card);
  }
  const shLabelsPlane = planes.find((plane) => plane.name === "shLabels")!;
  const shCentroidsPlane = planes.find(
    (plane) => plane.name === "shCentroids",
  )!;
  const connector = document.createElementNS(
    SVG_NAMESPACE,
    "svg",
  ) as unknown as SVGSVGElement;
  connector.setAttribute("class", "ffsplat-explorer-codebook-connector");
  connector.setAttribute("aria-hidden", "true");
  connector.setAttribute("focusable", "false");
  const connectorPath = document.createElementNS(
    SVG_NAMESPACE,
    "path",
  ) as unknown as SVGPathElement;
  connector.append(connectorPath);
  codebookGroup.append(
    codebookHeading,
    shLabelsPlane.card,
    shCentroidsPlane.card,
    connector,
  );

  const updateConnector = (hover: GridHover): void => {
    const groupBounds = codebookGroup.getBoundingClientRect();
    connector.setAttribute(
      "viewBox",
      `0 0 ${groupBounds.width} ${groupBounds.height}`,
    );
    if (
      hover.gridIndex === null ||
      !hover.gridPoint ||
      hover.mosaicLookupPoints.length === 0
    ) {
      connectorPath.setAttribute("d", "");
      connector.setAttribute("data-connector-count", "0");
      return;
    }
    const toGroupPoint = (
      canvas: HTMLCanvasElement,
      point: PixelPoint,
    ): PixelPoint => {
      const bounds = canvas.getBoundingClientRect();
      return [
        bounds.left -
          groupBounds.left +
          ((point[0] + 0.5) / canvas.width) * bounds.width,
        bounds.top -
          groupBounds.top +
          ((point[1] + 0.5) / canvas.height) * bounds.height,
      ];
    };
    const labelPoint = toGroupPoint(shLabelsPlane.canvas, hover.gridPoint);
    const path = hover.mosaicLookupPoints
      .map((point) => {
        const mosaicPoint = toGroupPoint(shCentroidsPlane.canvas, point);
        return `M ${labelPoint[0]} ${labelPoint[1]} L ${mosaicPoint[0]} ${mosaicPoint[1]}`;
      })
      .join(" ");
    connectorPath.setAttribute("d", path);
    connector.setAttribute(
      "data-connector-count",
      String(hover.mosaicLookupPoints.length),
    );
  };

  const updateCards = (hover: GridHover): void => {
    for (const plane of planes) {
      const marks = planeMarks(plane, hover);
      const point = marks.points[0] ?? null;
      redraw(plane, marks.points, marks.lookupPoints);
      const raw = point ? rawValue(plane, point) : "-";
      const decoded =
        hover.gridIndex === null
          ? hover.mosaicPoint
            ? "no Gaussian at mosaic texel"
            : "-"
          : hover.compactedIndex < 0
            ? "pruned by active mask"
            : decodedValue(
                data,
                plane,
                hover.compactedIndex,
                clusterAt(data, labels, hover.gridIndex),
              );
      plane.card.dataset.raw = raw;
      plane.card.dataset.decoded = decoded;
      plane.rawValue.textContent = raw;
      plane.decodedValue.textContent = decoded;
      if (plane.swatch) {
        plane.decodedValue.prepend(plane.swatch);
        const color =
          hover.compactedIndex < 0
            ? [0, 0, 0]
            : data.splats.colors.slice(
                hover.compactedIndex * 3,
                hover.compactedIndex * 3 + 3,
              );
        plane.swatch.style.backgroundColor = `rgb(${Array.from(color)
          .map((value) => Math.round(value * 255))
          .join(",")})`;
      }
    }
    updateConnector(hover);
  };

  const steer = (index: number): void => {
    if (index < 0) return;
    const base3 = index * 3;
    host.steerTo(
      Array.from(data.splats.means.slice(base3, base3 + 3)),
      Math.max(...data.splats.scales.slice(base3, base3 + 3)),
    );
  };
  const updateGrid = (u: number, v: number): ExplorerGridSelection => {
    const gridIndex = v * data.gridSide + u;
    const compactedIndex = data.compactedByGrid[gridIndex];
    const cluster = clusterAt(data, labels, gridIndex);
    updateCards({
      gridPoint: [u, v],
      gridIndex,
      compactedIndex,
      mosaicPoint: [cluster.label, cluster.slice],
      mosaicLookupPoints: shCentroidLookupCoordinates(
        data.meta.shN,
        cluster.label,
        cluster.slice,
      ),
    });
    readout.textContent = `pixel (${u}, ${v}) - grid ${gridIndex} - ${
      compactedIndex < 0 ? "pruned" : `active splat ${compactedIndex}`
    }`;
    steer(compactedIndex);
    return {
      u,
      v,
      gridIndex,
      compactedIndex: compactedIndex < 0 ? null : compactedIndex,
    };
  };
  const hoverMosaic = (x: number, y: number): void => {
    updateCards({
      gridPoint: null,
      gridIndex: null,
      compactedIndex: -1,
      mosaicPoint: [x, y],
      mosaicLookupPoints: [],
    });
    readout.textContent = `mosaic pixel (${x}, ${y}) - no Gaussian`;
  };
  const coordinates = (
    canvas: HTMLCanvasElement,
    texture: DecodedTexture,
    event: { readonly clientX: number; readonly clientY: number },
  ): readonly [number, number] => {
    const bounds = canvas.getBoundingClientRect();
    return [
      clampPixel(
        Math.floor(
          ((event.clientX - bounds.left) / bounds.width) * texture.width,
        ),
        texture.width,
      ),
      clampPixel(
        Math.floor(
          ((event.clientY - bounds.top) / bounds.height) * texture.height,
        ),
        texture.height,
      ),
    ];
  };
  let selectedGrid: ExplorerGridSelection | null = null;
  const selectGrid = (u: number, v: number): void => {
    const selection = updateGrid(u, v);
    selectedGrid = selection;
    if (selection.compactedIndex === null) host.clearSelection();
    else host.select(selection.compactedIndex);
  };
  const handleKeyDown = (event: KeyboardEvent): void => {
    const key = event.key;
    if (key === "Escape") {
      event.preventDefault();
      clearSelection();
      return;
    }
    const isArrow =
      key === "ArrowLeft" ||
      key === "ArrowRight" ||
      key === "ArrowUp" ||
      key === "ArrowDown";
    if (
      !isArrow &&
      key !== "Home" &&
      key !== "End" &&
      key !== "PageUp" &&
      key !== "PageDown"
    )
      return;
    event.preventDefault();
    if (!selectedGrid && isArrow) {
      const center = Math.floor(data.gridSide / 2);
      selectGrid(center, center);
      return;
    }
    const current = selectedGrid ?? {
      u: Math.floor(data.gridSide / 2),
      v: Math.floor(data.gridSide / 2),
    };
    const step = event.shiftKey ? 10 : 1;
    let u = current.u;
    let v = current.v;
    switch (key) {
      case "ArrowLeft":
        u -= step;
        break;
      case "ArrowRight":
        u += step;
        break;
      case "ArrowUp":
        v -= step;
        break;
      case "ArrowDown":
        v += step;
        break;
      case "Home":
        u = 0;
        break;
      case "End":
        u = data.gridSide - 1;
        break;
      case "PageUp":
        v = 0;
        break;
      case "PageDown":
        v = data.gridSide - 1;
        break;
    }
    selectGrid(clampPixel(u, data.gridSide), clampPixel(v, data.gridSide));
  };
  const clearSelection = (): void => {
    selectedGrid = null;
    host.clearSelection();
    for (const current of planes) redraw(current, [], []);
    updateConnector({
      gridPoint: null,
      gridIndex: null,
      compactedIndex: -1,
      mosaicPoint: null,
      mosaicLookupPoints: [],
    });
  };
  for (const plane of planes) {
    lifecycle.listen(plane.canvas, "pointermove", (event: PointerEvent) => {
      if (event.pointerType === "touch" || event.pointerType === "pen") return;
      const [x, y] = coordinates(plane.canvas, plane.texture, event);
      if (plane.synchronized) updateGrid(x, y);
      else hoverMosaic(x, y);
    });
    lifecycle.listen(plane.canvas, "click", (event: MouseEvent) => {
      if (plane.synchronized) {
        const [u, v] = coordinates(plane.canvas, plane.texture, event);
        selectGrid(u, v);
      }
    });
    if (plane.synchronized && !isCodebookPlane(plane))
      lifecycle.listen(plane.canvas, "keydown", handleKeyDown);
    lifecycle.listen(plane.canvas, "pointerleave", (event: PointerEvent) => {
      if (event.pointerType === "touch" || event.pointerType === "pen") return;
      clearSelection();
    });
  }
  updateCards({
    gridPoint: null,
    gridIndex: null,
    compactedIndex: -1,
    mosaicPoint: null,
    mosaicLookupPoints: [],
  });
  let destroyed = false;
  return {
    root,
    destroy: () => {
      if (destroyed) return;
      destroyed = true;
      lifecycle.destroy();
      root.remove();
    },
  };
};
