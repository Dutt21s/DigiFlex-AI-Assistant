import { useEffect, useState } from "react";
import * as api from "../api";
import type { ToolDecisionRecord, ToolInfo, ToolPolicy } from "../types";
import { Modal } from "./Modal";

const POLICY_LABEL: Record<ToolPolicy, string> = {
  auto: "Always allow",
  ask: "Ask first",
  never: "Never",
};

const POLICY_HINT: Record<ToolPolicy, string> = {
  auto: "Runs without asking.",
  ask: "Pauses for your approval each time.",
  never: "Hidden from the assistant entirely.",
};

const RISK_LABEL: Record<string, string> = {
  read: "Read-only",
  write: "Makes changes",
  destructive: "Destructive",
  internal: "Internal",
};

const DECISION_LABEL: Record<ToolDecisionRecord["decision"], string> = {
  auto: "Ran automatically",
  approve: "Allowed once",
  approve_always: "Always allowed",
  edit: "Allowed with edits",
  skip: "Skipped",
  blocked: "Blocked (Never)",
};

export function ToolsDialog({ onClose }: { onClose: () => void }) {
  const [tools, setTools] = useState<ToolInfo[] | null>(null);
  const [decisions, setDecisions] = useState<ToolDecisionRecord[]>([]);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState<string | null>(null);

  useEffect(() => {
    api.getTools().then(setTools).catch((e) => setError(e.message));
    api.getToolDecisions(15).then(setDecisions).catch(() => {});
  }, []);

  async function change(name: string, next: ToolPolicy | "default") {
    setSaving(name);
    setError("");
    try {
      const updated = next === "default" ? await api.resetToolPolicy(name) : await api.setToolPolicy(name, next);
      setTools((ts) => ts && ts.map((t) => (t.name === name ? updated : t)));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Couldn't save that change.");
    } finally {
      setSaving(null);
    }
  }

  return (
    <Modal title="Tools & permissions" onClose={onClose} wide>
      <p className="tools-intro">
        Choose which tools the assistant may run on its own. Read-only tools start as <strong>Always allow</strong>;
        tools that create or change things start as <strong>Ask first</strong>.
      </p>
      {error && <p className="tools-error" role="alert">{error}</p>}
      {!tools ? (
        <p className="tools-muted">Loading…</p>
      ) : (
        <ul className="tools-list">
          {tools.map((t) => (
            <li key={t.name} className="tools-row">
              <div className="tools-info">
                <div className="tools-name">
                  {t.label} <code>{t.name}</code>
                  <span className={`risk-badge risk-${t.risk}`}>{RISK_LABEL[t.risk] ?? t.risk}</span>
                </div>
                <div className="tools-desc">{t.description}</div>
                <div className="tools-muted">
                  {POLICY_HINT[t.policy]}
                  {!t.is_default && (
                    <>
                      {" "}
                      <button className="link-button" disabled={saving === t.name} onClick={() => change(t.name, "default")}>
                        Reset to default ({POLICY_LABEL[t.default_policy]})
                      </button>
                    </>
                  )}
                </div>
              </div>
              <div className="segmented" role="radiogroup" aria-label={`Policy for ${t.label}`}>
                {(["auto", "ask", "never"] as ToolPolicy[]).map((p) => (
                  <button
                    key={p}
                    role="radio"
                    aria-checked={t.policy === p}
                    className={t.policy === p ? "active" : ""}
                    disabled={saving === t.name}
                    onClick={() => t.policy !== p && change(t.name, p)}
                  >
                    {POLICY_LABEL[p]}
                  </button>
                ))}
              </div>
            </li>
          ))}
        </ul>
      )}

      <h3 className="tools-subhead">Recent decisions</h3>
      {decisions.length === 0 ? (
        <p className="tools-muted">No tool decisions yet.</p>
      ) : (
        <ul className="tools-decisions">
          {decisions.map((d) => (
            <li key={d.id}>
              <code>{d.tool_name}</code> · {DECISION_LABEL[d.decision] ?? d.decision}
              <span className="tools-muted"> · {new Date(d.created_at).toLocaleString()}</span>
            </li>
          ))}
        </ul>
      )}
    </Modal>
  );
}
