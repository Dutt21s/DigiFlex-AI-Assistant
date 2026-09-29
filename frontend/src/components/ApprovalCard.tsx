import { useState } from "react";
import type { PendingApproval } from "../types";

export function ApprovalCard({
  approval,
  onDecide,
}: {
  approval: PendingApproval;
  onDecide: (action: "approve" | "edit" | "skip", args?: Record<string, any>) => void;
}) {
  const [args, setArgs] = useState<Record<string, string>>(
    Object.fromEntries(Object.entries(approval.tool_args).map(([k, v]) => [k, String(v)])),
  );

  return (
    <div className="chat-message assistant">
      <div className="approval-card">
        <div className="approval-head">🛑 Wants to use a tool: <code>{approval.tool_name}</code></div>
        {Object.keys(args).length > 0 && (
          <div className="approval-fields">
            {Object.entries(args).map(([key, value]) => (
              <label key={key} className="approval-field">
                <span>{key}</span>
                <input
                  value={value}
                  onChange={(e) => setArgs((a) => ({ ...a, [key]: e.target.value }))}
                />
              </label>
            ))}
          </div>
        )}
        <div className="approval-actions">
          <button className="btn btn-primary" onClick={() => onDecide("approve")}>
            ✅ Approve
          </button>
          <button className="btn" onClick={() => onDecide("edit", args)}>
            ✏️ Approve edited
          </button>
          <button className="btn btn-ghost" onClick={() => onDecide("skip")}>
            ❌ Skip
          </button>
        </div>
      </div>
    </div>
  );
}