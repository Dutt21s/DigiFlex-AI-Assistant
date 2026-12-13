import { useState } from "react";
import type { PendingApproval, PendingToolCall, ToolDecision } from "../types";

type Choice = "once" | "always" | "skip";

const RISK_LABEL: Record<string, string> = {
  read: "Read-only",
  write: "Makes changes",
  destructive: "Destructive",
};

// Strings are edited as-is; anything else (numbers, lists, objects) as JSON
// so the edited value goes back to the tool with its original type.
function toText(value: unknown): string {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function fromText(text: string, original: unknown): unknown {
  if (typeof original === "string") return text;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function buildDecision(call: PendingToolCall, choice: Choice, texts: Record<string, string>): ToolDecision {
  if (choice === "skip") return { action: "skip" };
  const always = choice === "always";
  const edited = Object.entries(call.tool_args).some(([k, v]) => texts[k] !== toText(v));
  if (!edited) return { action: "approve", always };
  const args = Object.fromEntries(
    Object.entries(call.tool_args).map(([k, v]) => [k, fromText(texts[k], v)]),
  );
  return { action: "edit", args, always };
}

function ArgFields({
  texts,
  onChange,
}: {
  texts: Record<string, string>;
  onChange: (key: string, value: string) => void;
}) {
  if (Object.keys(texts).length === 0) return null;
  return (
    <div className="approval-fields">
      {Object.entries(texts).map(([key, value]) => (
        <label key={key} className="approval-field">
          <span>{key}</span>
          {value.length > 80 || value.includes("\n") ? (
            <textarea rows={4} value={value} onChange={(e) => onChange(key, e.target.value)} />
          ) : (
            <input value={value} onChange={(e) => onChange(key, e.target.value)} />
          )}
        </label>
      ))}
    </div>
  );
}

export function ApprovalCard({
  approval,
  onDecide,
}: {
  approval: PendingApproval;
  onDecide: (decisions: Record<string, ToolDecision>) => void;
}) {
  const calls = approval.tool_calls;
  const [texts, setTexts] = useState<Record<string, Record<string, string>>>(() =>
    Object.fromEntries(
      calls.map((c) => [
        c.tool_call_id,
        Object.fromEntries(Object.entries(c.tool_args).map(([k, v]) => [k, toText(v)])),
      ]),
    ),
  );
  const [choices, setChoices] = useState<Record<string, Choice>>(() =>
    Object.fromEntries(calls.map((c) => [c.tool_call_id, "once" as Choice])),
  );

  const setText = (id: string, key: string, value: string) =>
    setTexts((t) => ({ ...t, [id]: { ...t[id], [key]: value } }));

  const submit = (override?: Choice) =>
    onDecide(
      Object.fromEntries(
        calls.map((c) => [
          c.tool_call_id,
          buildDecision(c, override ?? choices[c.tool_call_id], texts[c.tool_call_id]),
        ]),
      ),
    );

  if (calls.length === 1) {
    const call = calls[0];
    return (
      <div className="chat-message assistant">
        <div className="approval-card" role="group" aria-label={`Approve ${call.tool_name}`}>
          <div className="approval-head">
            Wants to use <code>{call.tool_name}</code>
            <span className={`risk-badge risk-${call.risk}`}>{RISK_LABEL[call.risk] ?? call.risk}</span>
          </div>
          <ArgFields texts={texts[call.tool_call_id]} onChange={(k, v) => setText(call.tool_call_id, k, v)} />
          <div className="approval-actions">
            <button className="btn btn-primary" onClick={() => submit("once")}>
              Allow once
            </button>
            <button className="btn" onClick={() => submit("always")}>
              Always allow <code>{call.tool_name}</code>
            </button>
            <button className="btn btn-ghost" onClick={() => submit("skip")}>
              Skip
            </button>
          </div>
          <p className="approval-note">Edit a field before allowing to run the tool with your changes.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-message assistant">
      <div className="approval-card" role="group" aria-label="Approve tool calls">
        <div className="approval-head">Wants to use {calls.length} tools</div>
        {calls.map((call) => (
          <div key={call.tool_call_id} className="approval-call">
            <div className="approval-call-head">
              <code>{call.tool_name}</code>
              <span className={`risk-badge risk-${call.risk}`}>{RISK_LABEL[call.risk] ?? call.risk}</span>
              <div className="segmented" role="radiogroup" aria-label={`Decision for ${call.tool_name}`}>
                {(["once", "always", "skip"] as Choice[]).map((c) => (
                  <button
                    key={c}
                    role="radio"
                    aria-checked={choices[call.tool_call_id] === c}
                    className={choices[call.tool_call_id] === c ? "active" : ""}
                    onClick={() => setChoices((s) => ({ ...s, [call.tool_call_id]: c }))}
                  >
                    {c === "once" ? "Allow once" : c === "always" ? "Always allow" : "Skip"}
                  </button>
                ))}
              </div>
            </div>
            {choices[call.tool_call_id] !== "skip" && (
              <ArgFields texts={texts[call.tool_call_id]} onChange={(k, v) => setText(call.tool_call_id, k, v)} />
            )}
          </div>
        ))}
        <div className="approval-actions">
          <button className="btn btn-primary" onClick={() => submit()}>
            Continue
          </button>
          <button className="btn btn-ghost" onClick={() => submit("skip")}>
            Skip all
          </button>
        </div>
      </div>
    </div>
  );
}
