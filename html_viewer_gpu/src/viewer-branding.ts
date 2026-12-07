import type { ViewerBranding } from "./viewer-contracts.js";

// The mark and subtitle are inserted as text, so they cannot carry markup. An
// href is different: it becomes an attribute the browser will act on, and
// `javascript:` there would execute in the viewer's origin. Restrict it to
// schemes that can only navigate.
const isNavigableHref = (href: string): boolean => {
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(href.trim());
  if (!scheme) return true; // relative or fragment
  return ["http", "https", "mailto"].includes(scheme[1].toLowerCase());
};

export const parseViewerBranding = (
  value: unknown,
): ViewerBranding | undefined => {
  if (typeof value !== "object" || value === null) return undefined;
  const candidate = value as Record<string, unknown>;
  const mark = candidate.mark;
  if (typeof mark !== "string" || !mark) return undefined;
  const branding: { mark: string; href?: string; subtitle?: string } = {
    mark,
  };
  if (
    typeof candidate.href === "string" &&
    candidate.href &&
    isNavigableHref(candidate.href)
  )
    branding.href = candidate.href;
  if (typeof candidate.subtitle === "string" && candidate.subtitle)
    branding.subtitle = candidate.subtitle;
  return branding;
};

export const createBrandingElement = (
  value: unknown,
): HTMLDivElement | null => {
  const branding = parseViewerBranding(value);
  if (!branding) return null;

  const container = document.createElement("div");
  container.className = "ffsplat-branding";
  const mark = branding.href
    ? document.createElement("a")
    : document.createElement("span");
  mark.className = "ffsplat-branding-mark";
  mark.textContent = branding.mark ?? "";
  if (branding.href) {
    mark.setAttribute("href", branding.href);
    mark.setAttribute("rel", "noopener");
  }
  container.appendChild(mark);
  if (branding.subtitle) {
    const subtitle = document.createElement("span");
    subtitle.className = "ffsplat-branding-subtitle";
    subtitle.textContent = branding.subtitle;
    container.appendChild(subtitle);
  }
  return container;
};
