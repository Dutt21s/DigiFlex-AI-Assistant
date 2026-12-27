import { useEffect, useId, useRef, useState } from "react";
import type { PendingQuestion, QuestionAnswer, UserQuestion } from "../types";

// DFX-78: the assistant asks the user to choose instead of guessing. One card
// holds 1–4 questions; each has 2–4 choices (one, or several when
// multi_select) and an "Other" field for the user's own answer.

const MAX_OTHER = 500;

/** What the chat shows for the user's side of the exchange (matches the
 *  server's answer_summary, so a reopened chat reads the same). */
export function answerSummary(questions: UserQuestion[], answers: QuestionAnswer[] | null): string {
  if (!answers) return "Skipped the question";
  return questions
    .map((q, i) => {
      const a = answers[i];
      const value = [...a.selected, ...(a.other ? [a.other] : [])].join(", ");
      return questions.length === 1 ? value : `${q.header}: ${value}`;
    })
    .join(" · ");
}

/** The assistant's side: the questions, as the history shows them. */
export function questionMarkdown(questions: UserQuestion[]): string {
  return questions.map((q) => `**${q.header}** — ${q.question}`).join("\n\n");
}

function QuestionBlock({
  q,
  index,
  value,
  onChange,
}: {
  q: UserQuestion;
  index: number;
  value: QuestionAnswer;
  onChange: (a: QuestionAnswer) => void;
}) {
  const id = useId();
  const toggle = (label: string) => {
    if (q.multi_select) {
      const has = value.selected.includes(label);
      onChange({ ...value, selected: has ? value.selected.filter((s) => s !== label) : [...value.selected, label] });
    } else {
      onChange({ ...value, selected: value.selected[0] === label ? [] : [label] });
    }
  };
  return (
    <fieldset className="question-block">
      <legend>
        <span className="question-header">{q.header}</span>
        <span className="question-text">{q.question}</span>
        {q.multi_select && <span className="question-hint">Pick any that apply</span>}
      </legend>
      <div className="question-options" role={q.multi_select ? "group" : "radiogroup"} aria-label={q.question}>
        {q.options.map((o) => {
          const checked = value.selected.includes(o.label);
          return (
            <label key={o.label} className={`question-option ${checked ? "checked" : ""}`}>
              <input
                type={q.multi_select ? "checkbox" : "radio"}
                name={`${id}-q${index}`}
                checked={checked}
                onChange={() => toggle(o.label)}
                onClick={(e) => {
                  // A radio can be un-picked by clicking it again.
                  if (!q.multi_select && checked) {
                    e.preventDefault();
                    toggle(o.label);
                  }
                }}
              />
              <span className="question-option-text">
                <span className="question-option-label">{o.label}</span>
                {o.description && <span className="question-option-desc">{o.description}</span>}
              </span>
            </label>
          );
        })}
      </div>
      <label className="question-other">
        <span>Other</span>
        <input
          type="text"
          maxLength={MAX_OTHER}
          placeholder="Type your own answer"
          value={value.other ?? ""}
          onChange={(e) => onChange({ ...value, other: e.target.value })}
        />
      </label>
    </fieldset>
  );
}

export function QuestionCard({
  pending,
  onAnswer,
}: {
  pending: PendingQuestion;
  onAnswer: (answers: QuestionAnswer[] | null) => void;
}) {
  const { questions } = pending;
  const cardRef = useRef<HTMLFormElement>(null);
  // The composer is disabled while the card waits, so keyboard focus moves here.
  useEffect(() => {
    cardRef.current?.querySelector<HTMLInputElement>("input")?.focus();
  }, [pending.tool_call_id]);
  const [answers, setAnswers] = useState<QuestionAnswer[]>(() => questions.map(() => ({ selected: [], other: "" })));
  const complete = answers.every((a) => a.selected.length > 0 || (a.other ?? "").trim().length > 0);
  const submit = () =>
    complete && onAnswer(answers.map((a) => ({ selected: a.selected, other: (a.other ?? "").trim() || null })));
  return (
    <div className="chat-message assistant">
      <form
        ref={cardRef}
        className="question-card"
        aria-label="Question from the assistant"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <div className="question-card-head" role="status">
          {questions.length === 1 ? "A quick question" : "A few quick questions"}
        </div>
        {questions.map((q, i) => (
          <QuestionBlock
            key={`${pending.tool_call_id}-${i}`}
            q={q}
            index={i}
            value={answers[i]}
            onChange={(a) => setAnswers((all) => all.map((x, j) => (j === i ? a : x)))}
          />
        ))}
        <div className="approval-actions">
          <button type="submit" className="btn btn-primary" disabled={!complete}>
            Send answer
          </button>
          <button type="button" className="btn btn-ghost" onClick={() => onAnswer(null)}>
            Skip — let the assistant decide
          </button>
        </div>
      </form>
    </div>
  );
}
