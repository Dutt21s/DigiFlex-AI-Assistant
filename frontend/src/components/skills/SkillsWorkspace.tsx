import { useEffect, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import {
  ArrowLeft, ArrowRight, Plus, Search, Sparkles, FileText, Globe,
  ChartNoAxesCombined, PenLine, BriefcaseBusiness, ListChecks, Check,
  ChevronRight, Code, Eye, Play, LockKeyhole, Info, MessageSquare,
  FolderOpen, Layers, CircleHelp, RefreshCw, AlertCircle, ToggleLeft,
  ToggleRight, History,
} from "lucide-react";
import { AssistantMessage } from "../AssistantMessage";
import { skillDesigns, skillMarkdown } from "./skill-designs";
import type { SkillDesign } from "./skill-designs";
import * as api from "../../api";
import type { Skill } from "../../types";

const icons = [FileText, Globe, ChartNoAxesCombined, PenLine, BriefcaseBusiness, ListChecks];

const steps = [
  "The basics", "Instructions", "Capabilities",
  "Inputs & outputs", "Test your skill", "Review & publish",
];

const blank: SkillDesign = {
  id: "", name: "", category: "Writing", description: "",
  purpose: "", instructions: "", inputs: "", output: "Markdown",
  tools: [], examples: [],
};

const TOOL_MAP: Record<string, string> = {
  "Document retrieval": "retrieve_documents",
  "Web search": "web_search",
  "File analysis": "analyze_data",
  "File creation": "generate_file",
};
const TOOL_DISPLAY: Record<string, string> = {
  retrieve_documents: "Document retrieval",
  web_search: "Web search",
  analyze_data: "File analysis",
  generate_file: "File creation",
};

export default function SkillsWorkspace({
  mode, skillId, filters = {}, onNavigate,
}: {
  mode: "library" | "builder" | "details";
  skillId?: string;
  filters?: { q?: string; category?: string; collection?: string };
  onNavigate: (path: string) => void;
}) {
  return (
    <div className="app-shell skills-shell">
      <aside className="skills-sidebar" aria-label="Workspace navigation">
        <button className="skills-brand" onClick={() => onNavigate("chat")}>
          DigiFlex-AI<span>Your everyday assistant</span>
        </button>
        <button className="skill-button skill-primary" onClick={() => onNavigate("chat")}>
          <Plus size={16} /> New chat
        </button>
        <nav>
          <button onClick={() => onNavigate("chat")}><MessageSquare size={17} /> Chats</button>
          <button onClick={() => onNavigate("chat")}><FolderOpen size={17} /> Workspace home</button>
          <button
            className={mode === "library" || mode === "builder" || mode === "details" ? "selected" : ""}
            onClick={() => onNavigate("skills")}
          >
            <Sparkles size={17} /> Skill Library
          </button>
        </nav>
        <div className="skills-sidebar-tip">
          <Sparkles size={19} />
          <strong>A little expertise, on demand.</strong>
          <p>Skills give your assistant a focused way to tackle a task.</p>
        </div>
        <div className="skills-workspace-label">
          <span className="skill-avatar">P</span>
          <div>Personal workspace<small>Agent Skills</small></div>
        </div>
      </aside>

      <main className="skills-main">
        <header className="skills-topbar">
          <div>
            <button onClick={() => onNavigate("chat")}>Workspace</button>
            <ChevronRight size={14} />
            <button onClick={() => onNavigate("skills")}>Skill Library</button>
            {mode !== "library" && (
              <>
                <ChevronRight size={14} />
                <span>{mode === "builder" ? "Create a skill" : skillId ?? "Skill"}</span>
              </>
            )}
          </div>
        </header>

        <div className="skills-content">
          {mode === "library" ? (
            <Library filters={filters} onNavigate={onNavigate} />
          ) : mode === "builder" ? (
            <Builder onNavigate={onNavigate} />
          ) : skillId ? (
            <Details skillId={skillId} onNavigate={onNavigate} />
          ) : (
            <div className="skill-empty">
              <h1>Skill not found</h1>
              <button className="skill-button" onClick={() => onNavigate("skills")}>Back to Skill Library</button>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

function Library({
  filters, onNavigate,
}: {
  filters: { q?: string; category?: string; collection?: string };
  onNavigate: (path: string) => void;
}) {
  const [skills, setSkills] = useState<Skill[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [q, setQ] = useState(filters.q ?? "");
  const [category, setCategory] = useState(filters.category ?? "All categories");
  const [collection, setCollection] = useState(filters.collection ?? "All skills");

  const load = () => {
    setLoading(true);
    api.getSkills().then(setSkills).catch((e) => setError(e.message)).finally(() => setLoading(false));
  };
  useEffect(load, []);

  const filtered = skills.filter((s) => {
    if (collection === "Platform skills" && s.source !== "platform") return false;
    if (collection === "My skills" && s.source !== "user") return false;
    if (category !== "All categories" && s.category !== category) return false;
    if (q && !`${s.name} ${s.description}`.toLowerCase().includes(q.toLowerCase())) return false;
    return true;
  });

  const counts = {
    "All skills": skills.length,
    "Platform skills": skills.filter((s) => s.source === "platform").length,
    "My skills": skills.filter((s) => s.source === "user").length,
  };

  return (
    <>
      <div className="skills-heading">
        <div>
          <span className="skill-eyebrow">YOUR ASSISTANT, WITH MORE POSSIBILITIES</span>
          <h1>Skill Library</h1>
          <p>A little expertise for whatever you're working on.</p>
        </div>
        <button className="skill-button skill-primary" onClick={() => onNavigate("skills/new")}>
          <Plus size={17} /> Create a skill
        </button>
      </div>

      <section className="skills-intro">
        <div className="skill-intro-icon"><Sparkles size={23} /></div>
        <div>
          <h2>Just ask. Your assistant finds the right skill.</h2>
          <p>Designed to work naturally in chat, with specialized instructions for the task at hand.</p>
          <span>Browse a skill to explore what it can do <ArrowRight size={13} /></span>
        </div>
        <Layers size={70} className="skills-intro-art" aria-hidden="true" />
      </section>

      <div className="skill-collections" role="group" aria-label="Skill collections">
        {(["All skills", "Platform skills", "My skills"] as const).map((name) => (
          <button key={name} aria-pressed={collection === name} onClick={() => setCollection(name)}>
            {name}<span>{counts[name]}</span>
          </button>
        ))}
      </div>

      <div className="skills-filter">
        <label className="skill-search">
          <Search size={17} />
          <input aria-label="Search skills" placeholder="Search skills by name or capability…"
            value={q} onChange={(e) => setQ(e.target.value)} />
        </label>
        <label className="skill-category">
          Category
          <select aria-label="Filter by category" value={category} onChange={(e) => setCategory(e.target.value)}>
            {["All categories", "Documents", "Research", "Data", "Writing", "Business", "Analytics", "Strategy", "Productivity"].map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <button className="skill-button" onClick={load} title="Refresh" style={{ minHeight: 38, padding: "0 12px" }}>
          <RefreshCw size={14} />
        </button>
      </div>

      {loading && <p className="skill-inline-note">Loading skills…</p>}
      {error && <p style={{ color: "var(--error, red)", fontSize: 12 }}><AlertCircle size={13} /> {error}</p>}

      {!loading && (
        <div className="skill-grid">
          {filtered.map((s) => {
            const designIdx = skillDesigns.findIndex((d) => d.id === s.id);
            const Icon = icons[designIdx >= 0 ? designIdx : 0] ?? Sparkles;
            return (
              <button
                key={s.id}
                className={`skill-card skill-tone-${s.category.toLowerCase()}`}
                onClick={() => onNavigate(`skills/${s.id}`)}
              >
                <div className="skill-card-top">
                  <span className="skill-card-icon"><Icon size={23} /></span>
                  <span className="skill-category-pill">{s.category}</span>
                </div>
                <h2>{s.name}</h2>
                <p>{s.description}</p>
                <div className="skill-card-bottom">
                  <span>
                    <Layers size={13} />
                    {s.source === "platform" ? "Platform" : "My skill"}
                    {s.status !== "published" && ` · ${s.status}`}
                  </span>
                  <ArrowRight size={17} />
                </div>
              </button>
            );
          })}
        </div>
      )}

      {!loading && filtered.length === 0 && (
        <div className="skill-empty">
          <Sparkles size={30} />
          <h2>{collection === "My skills" ? "Your expertise belongs here." : "No matching skills"}</h2>
          <p>{collection === "My skills" ? "Start with an idea and turn it into your own reusable skill." : "Try another name or category."}</p>
          <button className="skill-button" onClick={() => onNavigate("skills/new")}>
            Create a skill <ArrowRight size={15} />
          </button>
        </div>
      )}
    </>
  );
}

function MarkdownEditor({
  value, onChange, readOnly = false,
}: {
  value: string;
  onChange?: (value: string) => void;
  readOnly?: boolean;
}) {
  return (
    <Tabs.Root defaultValue="source" className="skill-editor">
      <div className="skill-editor-bar">
        <span><FileText size={15} /> SKILL.md {readOnly && <LockKeyhole size={13} />}</span>
        <Tabs.List aria-label="File view">
          <Tabs.Trigger value="source"><Code size={14} /> Source</Tabs.Trigger>
          <Tabs.Trigger value="preview"><Eye size={14} /> Preview</Tabs.Trigger>
        </Tabs.List>
      </div>
      <Tabs.Content value="source">
        <textarea aria-label="SKILL.md source" spellCheck={false} readOnly={readOnly}
          value={value} onChange={(e) => onChange?.(e.target.value)} />
        <div className="skill-editor-footer">
          Markdown · YAML frontmatter
          <span>{readOnly ? "Platform definition · read only" : "Unsaved draft"}</span>
        </div>
      </Tabs.Content>
      <Tabs.Content value="preview">
        <div className="skill-markdown"><AssistantMessage text={value} documents={[]} /></div>
      </Tabs.Content>
    </Tabs.Root>
  );
}

function Playground({ skillId }: { skillId?: string }) {
  const [prompt, setPrompt] = useState("");
  const [result, setResult] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  async function runTest() {
    if (!skillId || !prompt.trim()) return;
    setRunning(true);
    setResult("");
    setError("");
    try {
      for await (const evt of api.testSkill(skillId, prompt)) {
        if (evt.type === "token") setResult((r) => r + evt.text);
        else if (evt.type === "error") setError(evt.message);
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="skill-playground">
      <div className="skill-panel">
        <span className="skill-eyebrow">TEST INPUT</span>
        <h2>Try a real-world request</h2>
        <p>Test before publishing, then refine your instructions.</p>
        <label>
          Sample prompt
          <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)}
            placeholder="What would you ask this skill to do?" />
        </label>
        <button className="skill-button skill-primary" disabled={!skillId || !prompt.trim() || running}
          onClick={runTest}>
          <Play size={15} /> {running ? "Running…" : "Run test"}
        </button>
        {!skillId && <p className="skill-inline-note">Save and publish the skill first to enable testing.</p>}
        {error && <p style={{ color: "var(--error, red)", fontSize: 12, marginTop: 8 }}>{error}</p>}
      </div>
      <div className="skill-test-output" style={result ? { display: "block", padding: 24 } : {}}>
        {result ? (
          <AssistantMessage text={result} documents={[]} />
        ) : (
          <div>
            <span className="skill-card-icon"><Play size={23} /></span>
            <h3>Your results will appear here</h3>
            <p>Review the response, execution status and errors after a test run.</p>
            <span className="skill-category-pill">{skillId ? "Ready" : "Not connected"}</span>
          </div>
        )}
      </div>
    </div>
  );
}

function Details({ skillId, onNavigate }: { skillId: string; onNavigate: (path: string) => void }) {
  const [skill, setSkill] = useState<Skill | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [content, setContent] = useState("");
  const [saveMsg, setSaveMsg] = useState("");

  const load = () => {
    setLoading(true);
    api.getSkill(skillId)
      .then((s) => { setSkill(s); setContent(s.content ?? ""); })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };
  useEffect(load, [skillId]);

  async function saveContent() {
    if (!skill) return;
    setSaving(true); setSaveMsg("");
    try {
      const updated = await api.updateSkillContent(skill.id, content);
      setSkill(updated); setContent(updated.content ?? "");
      setSaveMsg("Saved.");
    } catch (e: any) { setSaveMsg(`Error: ${e.message}`); }
    finally { setSaving(false); }
  }

  async function publish() {
    if (!skill) return;
    setSaving(true); setSaveMsg("");
    try {
      const updated = await api.publishSkill(skill.id);
      setSkill(updated); setSaveMsg("Published!");
    } catch (e: any) { setSaveMsg(`Error: ${e.message}`); }
    finally { setSaving(false); }
  }

  async function toggleDisable() {
    if (!skill) return;
    setSaving(true); setSaveMsg("");
    try {
      const updated = skill.status === "disabled"
        ? await api.enableSkill(skill.id)
        : await api.disableSkill(skill.id);
      setSkill(updated);
      setSaveMsg(updated.status === "disabled" ? "Disabled." : "Enabled.");
    } catch (e: any) { setSaveMsg(`Error: ${e.message}`); }
    finally { setSaving(false); }
  }

  async function rollback(version: number) {
    if (!skill) return;
    setSaving(true); setSaveMsg("");
    try {
      const updated = await api.rollbackSkill(skill.id, version);
      setSkill(updated); setContent(updated.content ?? "");
      setSaveMsg(`Rolled back to v${version}.`);
    } catch (e: any) { setSaveMsg(`Error: ${e.message}`); }
    finally { setSaving(false); }
  }

  if (loading) return <p className="skill-inline-note">Loading…</p>;
  if (error) return <p style={{ color: "var(--error,red)", fontSize: 12 }}>{error}</p>;
  if (!skill) return null;

  const isReadOnly = skill.source === "platform";
  const designMatch = skillDesigns.find((d) => d.id === skill.id);

  return (
    <>
      <button className="skill-back" onClick={() => onNavigate("skills")}>
        <ArrowLeft size={15} /> Back to library
      </button>
      <div className="skills-heading skill-detail-heading">
        <div>
          <span className="skill-category-pill">
            {skill.category} · {skill.source === "platform" ? "Platform" : "My skill"}
          </span>
          <h1>{skill.name}</h1>
          <p>{skill.description}</p>
        </div>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          {skill.source !== "platform" && (
            <button className="skill-button" onClick={toggleDisable} disabled={saving}>
              {skill.status === "disabled"
                ? <><ToggleLeft size={15} /> Enable</>
                : <><ToggleRight size={15} /> Disable</>}
            </button>
          )}
          {skill.status !== "published" && (
            <button className="skill-button skill-primary" onClick={publish} disabled={saving}>
              <Sparkles size={16} /> Publish
            </button>
          )}
        </div>
      </div>
      {saveMsg && <p className="skill-inline-note" style={{ marginBottom: 12 }}>{saveMsg}</p>}
      <div className="skill-detail-meta">
        <span><Layers size={14} /> {skill.source === "platform" ? "Platform-owned" : "User-created"}</span>
        <span><FileText size={14} /> SKILL.md definition</span>
        <span style={{ color: skill.status === "published" ? "var(--accent)" : undefined }}>
          {skill.status === "published" ? "● Published" : skill.status === "disabled" ? "○ Disabled" : "○ Draft"}
        </span>
        {isReadOnly && <span><LockKeyhole size={14} /> Read only</span>}
      </div>

      <Tabs.Root defaultValue="overview" className="skill-detail-tabs">
        <Tabs.List aria-label="Skill details">
          <Tabs.Trigger value="overview">Overview</Tabs.Trigger>
          <Tabs.Trigger value="definition">SKILL.md</Tabs.Trigger>
          <Tabs.Trigger value="test">Playground</Tabs.Trigger>
          <Tabs.Trigger value="versions">Version history</Tabs.Trigger>
        </Tabs.List>

        <Tabs.Content value="overview">
          <div className="skill-detail-grid">
            <div className="skill-panel">
              <h2>What this skill does</h2>
              <p>{designMatch?.purpose ?? skill.description}</p>
              {(skill.example_prompts ?? []).length > 0 && (
                <>
                  <h3>Try asking</h3>
                  {(skill.example_prompts ?? []).map((e) => (
                    <blockquote key={e}>"{e}"</blockquote>
                  ))}
                </>
              )}
              <h3>How it works</h3>
              <ol className="skill-workflow">
                <li>Understand your request</li>
                <li>Check inputs and authorized resources</li>
                <li>Follow the skill's instructions</li>
                <li>Return a focused, useful response</li>
              </ol>
            </div>
            <div>
              <section className="skill-panel">
                {skill.input_requirements && (
                  <><h3>Required inputs</h3><p>{skill.input_requirements}</p></>
                )}
                {skill.output_format && (
                  <><h3>Expected output</h3><p>{skill.output_format}</p></>
                )}
                <h3>Capabilities</h3>
                <div className="skill-tags">
                  {(skill.tools ?? []).length ? (
                    (skill.tools ?? []).map((t) => <span key={t}>{TOOL_DISPLAY[t] ?? t}</span>)
                  ) : (
                    <span>No external tools</span>
                  )}
                </div>
              </section>
            </div>
          </div>
        </Tabs.Content>

        <Tabs.Content value="definition">
          <MarkdownEditor value={content} onChange={isReadOnly ? undefined : setContent} readOnly={isReadOnly} />
          {!isReadOnly && (
            <div style={{ display: "flex", gap: 10, marginTop: 14 }}>
              <button className="skill-button" onClick={saveContent} disabled={saving}>
                {saving ? "Saving…" : "Save draft"}
              </button>
              <button className="skill-button skill-primary" onClick={publish} disabled={saving}>
                <Sparkles size={14} /> Publish
              </button>
            </div>
          )}
        </Tabs.Content>

        <Tabs.Content value="test">
          <Playground skillId={skill.status === "published" ? skill.id : undefined} />
        </Tabs.Content>

        <Tabs.Content value="versions">
          {(skill.versions ?? []).length === 0 ? (
            <div className="skill-empty">
              <Layers size={30} />
              <h2>No published versions yet</h2>
              <p>Publish this skill to create an immutable version snapshot.</p>
            </div>
          ) : (
            <div className="skill-panel">
              <h2>Version history</h2>
              {(skill.versions ?? []).map((v) => (
                <div key={v.version_number} style={{ display: "flex", alignItems: "center", gap: 16, padding: "12px 0", borderBottom: "1px solid var(--border)", fontSize: 12 }}>
                  <History size={14} style={{ color: "var(--muted)", flexShrink: 0 }} />
                  <span style={{ flex: 1 }}>Version {v.version_number}</span>
                  <span style={{ color: "var(--muted)" }}>{new Date(v.published_at).toLocaleString()}</span>
                  {v.version_number !== skill.current_version && !isReadOnly && (
                    <button className="skill-button" style={{ padding: "6px 10px", minHeight: 32, fontSize: 11 }}
                      onClick={() => rollback(v.version_number)} disabled={saving}>
                      Restore
                    </button>
                  )}
                  {v.version_number === skill.current_version && (
                    <span className="skill-category-pill">Current</span>
                  )}
                </div>
              ))}
            </div>
          )}
        </Tabs.Content>
      </Tabs.Root>
    </>
  );
}

function Builder({ onNavigate }: { onNavigate: (path: string) => void }) {
  const [step, setStep] = useState(0);
  const [draft, setDraft] = useState<SkillDesign>({ ...blank });
  const [source, setSource] = useState<string | null>(null);
  const [visibility] = useState("Only me");
  const [saving, setSaving] = useState(false);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [saveMsg, setSaveMsg] = useState("");

  const update = (key: keyof SkillDesign, value: string | string[]) => {
    setDraft((d) => ({ ...d, [key]: value }));
    setSource(null);
  };

  const field = (
    label: string,
    key: "name" | "description" | "purpose" | "instructions" | "inputs" | "output",
    hint: string,
    multiline = false,
  ) => (
    <label>
      {label}
      {multiline ? (
        <textarea placeholder={hint} value={draft[key]} onChange={(e) => update(key, e.target.value)} />
      ) : (
        <input placeholder={hint} value={draft[key]} onChange={(e) => {
          update(key, e.target.value);
          if (key === "name")
            setDraft((d) => ({
              ...d,
              id: e.target.value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, ""),
            }));
        }} />
      )}
    </label>
  );

  async function saveDraft() {
    if (!draft.name.trim()) { setSaveMsg("Add a skill name first."); return; }
    setSaving(true); setSaveMsg("");
    try {
      const backendTools = draft.tools.map((t) => TOOL_MAP[t] ?? t);
      const created = await api.createSkill({
        name: draft.name,
        description: draft.description,
        category: draft.category,
        instructions: draft.instructions || "Describe what this skill should do.",
        tools: backendTools,
        example_prompts: draft.examples.filter(Boolean),
        input_requirements: draft.inputs,
        output_format: draft.output,
      });
      setSavedId(created.id);
      setSaveMsg(`Draft saved as "${created.id}".`);
    } catch (e: any) { setSaveMsg(`Error: ${e.message}`); }
    finally { setSaving(false); }
  }

  async function publishDraft() {
    if (!savedId) { await saveDraft(); return; }
    setSaving(true); setSaveMsg("");
    try {
      await api.publishSkill(savedId);
      setSaveMsg("Published! Redirecting…");
      setTimeout(() => onNavigate(`skills/${savedId}`), 800);
    } catch (e: any) { setSaveMsg(`Error: ${e.message}`); }
    finally { setSaving(false); }
  }

  return (
    <>
      <button className="skill-back" onClick={() => onNavigate("skills")}>
        <ArrowLeft size={15} /> Back to library · unsaved changes will be lost
      </button>
      <div className="skills-heading">
        <div>
          <span className="skill-eyebrow">MAKE IT YOUR OWN</span>
          <h1>Create a skill</h1>
          <p>Turn what you know into something your assistant can do.</p>
        </div>
        <span className="skill-category-pill">{savedId ? "Draft saved" : "Unsaved"}</span>
      </div>
      <div className="skill-builder-layout">
        <nav className="skill-steps" aria-label="Skill builder steps">
          {steps.map((name, i) => (
            <button key={name} onClick={() => setStep(i)} aria-current={step === i ? "step" : undefined}>
              <span>{i < step ? <Check size={15} /> : i + 1}</span>
              <div>
                {name}
                <small>{["Give your skill an identity", "Teach it how to help", "Choose what it can access",
                  "Define a useful result", "Try it before sharing", "Set availability"][i]}</small>
              </div>
            </button>
          ))}
          <div className="skill-builder-help">
            <CircleHelp size={18} />
            <p>Start simple. A clear goal and a few good examples go a long way.</p>
          </div>
        </nav>

        <section className="skill-builder-body">
          <div className="skill-panel">
            <span className="skill-eyebrow">STEP {step + 1} OF 6</span>
            <h2>{steps[step]}</h2>
            <p>{["Every great skill starts with a clear purpose.",
              "Tell your assistant what to do, and how to do it well.",
              "Give your skill only the capabilities it needs.",
              "Make it clear what goes in and what comes out.",
              "See how your skill handles an everyday request.",
              "Review your definition and choose who can use it."][step]}</p>
            <div className="skill-form">
              {step === 0 && (
                <>
                  {field("Skill name", "name", "e.g. Customer feedback analyst")}
                  <small className="skill-inline-note">Skill ID: {draft.id || "generated-from-your-name"}</small>
                  {field("Description", "description", "A short explanation of what this skill helps people do.", true)}
                  <label>
                    Category
                    <select value={draft.category} onChange={(e) => update("category", e.target.value)}>
                      {["Writing", "Documents", "Research", "Data", "Business", "Analytics", "Strategy", "Productivity", "Other"].map((c) => (
                        <option key={c}>{c}</option>
                      ))}
                    </select>
                  </label>
                  {field("Intended use case", "purpose", "When would someone use this skill?", true)}
                </>
              )}
              {step === 1 && (
                <>
                  {field("What should this skill do?", "instructions", "Describe the goal, behavior, workflow and constraints…", true)}
                  <label>
                    Example prompts <span className="skill-inline-note">One per line</span>
                    <textarea placeholder="Summarize the recurring themes in this customer feedback."
                      value={draft.examples.join("\n")}
                      onChange={(e) => update("examples", e.target.value.split("\n"))} />
                  </label>
                </>
              )}
              {step === 2 && (
                <>
                  <p className="skill-inline-note">Capability options map to your backend tools.</p>
                  {["Document retrieval", "Web search", "File analysis", "File creation"].map((t) => (
                    <label className="skill-capability" key={t}>
                      <input type="checkbox" checked={draft.tools.includes(t)}
                        onChange={(e) => update("tools", e.target.checked ? [...draft.tools, t] : draft.tools.filter((x) => x !== t))} />
                      <div>
                        <strong>{t}</strong>
                        <small>{t === "Web search" ? "Find current information and sources."
                          : t === "File analysis" ? "Work with CSV and Excel data."
                          : t === "File creation" ? "Create PDF, Word, Excel, PowerPoint and other files. Runs only if File creation is set to Always allow in Tools & permissions."
                          : "Read relevant information from workspace files."}</small>
                      </div>
                    </label>
                  ))}
                  <h3>Knowledge sources <span className="skill-inline-note">Optional</span></h3>
                  <div className="skill-knowledge">
                    <FolderOpen size={24} />
                    <p>Add reference files from your Space.</p>
                    <button disabled className="skill-button">Choose reference files</button>
                    <small>Skill resource linking requires your backend.</small>
                  </div>
                </>
              )}
              {step === 3 && (
                <>
                  {field("Required inputs", "inputs", "e.g. A feedback file and the product name", true)}
                  {field("Expected output", "output", "Describe the format, sections and structure.", true)}
                </>
              )}
              {step === 4 && <Playground skillId={savedId ?? undefined} />}
              {step === 5 && (
                <>
                  <div className="skill-review">
                    <h3>{draft.name || "Untitled skill"}</h3>
                    <p>{draft.description || "Add a description in The basics."}</p>
                    <span className="skill-category-pill">{draft.category}</span>
                  </div>
                  <label>
                    Visibility
                    <select value={visibility} onChange={() => {}}>
                      <option>Only me</option>
                      <option>My workspace</option>
                    </select>
                  </label>
                  {saveMsg && <p className="skill-inline-note" style={{ marginTop: 8 }}>{saveMsg}</p>}
                  <div className="skill-actions">
                    <button className="skill-button" onClick={saveDraft} disabled={saving}>
                      {saving ? "Saving…" : "Save draft"}
                    </button>
                    <button className="skill-button skill-primary" onClick={publishDraft} disabled={saving}>
                      <Sparkles size={14} /> Publish skill
                    </button>
                  </div>
                </>
              )}
            </div>
          </div>

          {step !== 4 && (
            <details className="skill-advanced">
              <summary>
                <Code size={16} /> {step === 5 ? "Review your SKILL.md definition" : "Advanced: edit SKILL.md"}
                <ChevronRight size={15} />
              </summary>
              <MarkdownEditor value={source ?? skillMarkdown(draft)} onChange={setSource} />
              <p className="skill-inline-note">Direct edits are retained between steps. Changing builder fields regenerates the definition.</p>
            </details>
          )}

          <footer className="skill-builder-footer">
            <button className="skill-button" disabled={step === 0} onClick={() => setStep((s) => s - 1)}>
              <ArrowLeft size={15} /> Back
            </button>
            <span>{step + 1} / 6</span>
            {step < 5 ? (
              <button className="skill-button skill-primary" onClick={() => setStep((s) => s + 1)}>
                Continue <ArrowRight size={15} />
              </button>
            ) : (
              <button className="skill-button" onClick={() => onNavigate("skills")}>
                Return to library
              </button>
            )}
          </footer>
        </section>
      </div>
    </>
  );
}
