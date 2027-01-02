// Tiny hash router: "#/" (home) and "#/jobs/:id". Hash routing works with any static file
// server (the backend does not need an SPA fallback), and keeps ?mock=1 in location.search.
import { useEffect, useState } from "react";

export type Route = { name: "home" } | { name: "job"; id: string; tab?: string; query?: Record<string, string> };

export function parseHash(hash: string): Route {
  const h = hash.replace(/^#/, "");
  const m = h.match(/^\/jobs\/([^/?]+)(?:\/([a-z]+))?/);
  if (m) {
    const q = h.indexOf("?");
    const query = q >= 0 ? Object.fromEntries(new URLSearchParams(h.slice(q + 1))) : undefined;
    return { name: "job", id: decodeURIComponent(m[1]), tab: m[2], ...(query ? { query } : {}) };
  }
  return { name: "home" };
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(location.hash));
  useEffect(() => {
    const on = () => setRoute(parseHash(location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export const jobHref = (id: string, tab?: string) => `#/jobs/${encodeURIComponent(id)}${tab ? `/${tab}` : ""}`;
