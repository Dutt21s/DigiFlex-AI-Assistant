import { useEffect, useState } from "react";
import { Modal } from "./Modal";
import { getKg } from "../api";
import type { KgInfo } from "../types";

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
          <iframe title="Knowledge graph" srcDoc={kg.html} className="kg-frame" />
        </>
      )}
    </Modal>
  );
}