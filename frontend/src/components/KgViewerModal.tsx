import { useEffect, useState } from "react";
import { Modal } from "./Modal";
import { getKg } from "../api";
import type { KgInfo } from "../types";

/** Adds a Content-Security-Policy as the first element of the graph page
 *  (DFX-12): scripts only from the app's pinned vis-network and the page
 *  itself, and no fetch, form posts or base changes. Anything later in the
 *  page, such as entity data, can't loosen a policy that is already set. */
export function withGraphCsp(html: string, origin = window.location.origin): string {
  const csp = [
    "default-src 'none'",
    `script-src 'unsafe-inline' ${origin}/api/vendor/`,
    "style-src 'unsafe-inline'",
    "img-src data: blob:",
    "font-src data:",
    "connect-src 'none'",
    "form-action 'none'",
    "base-uri 'none'",
  ].join("; ");
  const meta = `<meta http-equiv="Content-Security-Policy" content="${csp}">`;
  return /<head[^>]*>/i.test(html) ? html.replace(/<head[^>]*>/i, (head) => head + meta) : meta + html;
}

export function KgViewerModal({ filename, onClose }: { filename: string; onClose: () => void }) {
  const [kg, setKg] = useState<KgInfo | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getKg(filename)
      .then(setKg)
      .catch((e) => setError(String(e.message || e)));
  }, [filename]);

  return (
    <Modal title={`Knowledge Graph — ${filename}`} onClose={onClose} wide>
      {error && <div className="banner banner-error">{error}</div>}
      {!kg && !error && <div className="banner">Loading graph…</div>}
      {kg && (
        <>
          <p className="kg-stats">
            {kg.node_count} entities · {kg.rel_count} relationships — try the layout dropdown
            inside the graph
          </p>
          {/* Graph pages run vis-network, but never with the app's origin:
              allow-scripts without allow-same-origin gives the frame an
              opaque origin (DFX-12). */}
          <iframe title="Knowledge graph" srcDoc={withGraphCsp(kg.html)} className="kg-frame"
                  sandbox="allow-scripts" referrerPolicy="no-referrer" />
        </>
      )}
    </Modal>
  );
}