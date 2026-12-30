import { Ban, Check, Loader2, X } from "lucide-react";
import type { ReasoningStep } from "../types";

// A skill's tool calls as reasoning steps (DFX-115 backend, DFX-121 view).
// Live while the skill runs; afterwards a collapsed "Used N tools" under the
// answer. They are saved on the answer, so a reopened chat shows them too
// (DFX-135). The activity panel keeps listing chat-turn tools only.

const STATUS_LABEL: Record<ReasoningStep["status"], string> = {
  running: "Running",
  done: "Done",
  error: "Failed",
  blocked: "Not allowed for this skill",
};

function StepIcon({ status }: { status: ReasoningStep["status"] }) {
  if (status === "running") return <Loader2 size={13} className="skill-step-spin" aria-hidden="true" />;
  if (status === "done") return <Check size={13} aria-hidden="true" />;
  if (status === "error") return <X size={13} aria-hidden="true" />;
  return <Ban size={13} aria-hidden="true" />;
}

function StepList({ steps }: { steps: ReasoningStep[] }) {
  return (
    <ol className="skill-steps-list">
      {steps.map((s) => (
        <li key={s.tool_call_id || s.index} className={`skill-step skill-step-${s.status}`}
            title={`${s.tool}${s.summary ? `: ${s.summary}` : ""} (${STATUS_LABEL[s.status]})`}>
          <StepIcon status={s.status} />
          <span className="skill-step-text">
            <span className="skill-step-tool">{s.tool}</span>
            {s.summary && <span className="skill-step-summary">{s.summary}</span>}
          </span>
          <span className="sr-only">{STATUS_LABEL[s.status]}</span>
        </li>
      ))}
    </ol>
  );
}

/** Steps of the skill that is running now. */
export function LiveSkillSteps({ steps }: { steps: ReasoningStep[] }) {
  if (!steps.length) return null;
  return (
    <section className="skill-steps skill-steps-live" aria-label="Skill steps" aria-live="polite">
      <StepList steps={steps} />
    </section>
  );
}

/** Steps of a finished answer, collapsed. */
export function SkillStepsSummary({ steps }: { steps: ReasoningStep[] }) {
  if (!steps.length) return null;
  // A failed call ran and went wrong; a blocked one never ran (DFX-149).
  const failed = steps.filter((s) => s.status === "error").length;
  const blocked = steps.filter((s) => s.status === "blocked").length;
  const notes = [failed && `${failed} failed`, blocked && `${blocked} not allowed`].filter(Boolean);
  return (
    <details className="skill-steps skill-steps-done">
      <summary>
        Used {steps.length} {steps.length === 1 ? "tool" : "tools"}
        {notes.length ? ` · ${notes.join(", ")}` : ""}
      </summary>
      <StepList steps={steps} />
    </details>
  );
}

/** Add or update a step: one entry per tool call, in the order they started. */
export function upsertStep(steps: ReasoningStep[], step: ReasoningStep): ReasoningStep[] {
  const key = step.tool_call_id || String(step.index);
  const i = steps.findIndex((s) => (s.tool_call_id || String(s.index)) === key);
  if (i === -1) return [...steps, step];
  const next = steps.slice();
  next[i] = { ...steps[i], ...step };
  return next;
}
