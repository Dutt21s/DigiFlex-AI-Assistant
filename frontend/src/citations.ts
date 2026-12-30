import DOMPurify from "dompurify";
import { marked } from "marked";

export interface CitationSource {
  title: string;
  url: string;
}

export type MessageSegment =
  | { type: "html"; html: string }
  | { type: "citation"; sources: CitationSource[] };

const CITATION_RE = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g;
// Matches generated file links like [name](/api/generated/file.pdf) — relative URLs
const GENERATED_RE = /\[([^\]]+)\]\(\s*(\/api\/generated\/[^\s)]+)\s*\)/g;
// Private-use unicode char — will never collide with real message text, and
// marked won't try to interpret it as markdown syntax, so splitting the
// rendered HTML back on this token is safe.
const TOKEN_CHAR = "\uE000";

const ALLOWED_TAGS = [
  "p", "br", "strong", "em", "del", "code", "pre", "ul", "ol", "li",
  "blockquote", "hr", "h1", "h2", "h3", "h4", "h5", "h6",
  "table", "thead", "tbody", "tr", "th", "td", "a",
];
const ALLOWED_ATTR = ["href", "title", "start", "align"];

// Regex to pre-process generated file links before markdown rendering
// so they survive DOMPurify (which strips relative hrefs by default).
const GENERATED_LINK_RE = /\[([^\]]+)\]\(\s*(\/api\/generated\/[^\s)]+)\s*\)/g;

// The model's own citation markup (DFX-143), e.g. U+E200 "cite" U+E202
// "turn0search0" U+E201: private-use characters that would show as boxes
// plus "citeturn0search0". Same rules as core/model_text.py, which keeps it
// out of stored answers; stripping here also cleans messages saved before
// that. This runs on the whole text so far, so a span split across streamed
// tokens is removed while it is still open (the unclosed-tail rule).
const MARKUP_SPAN_RE = /\uE200[^\uE200\uE201]*\uE201/g;
const MARKUP_UNCLOSED_TAIL_RE = /\uE200[^\uE200\uE201\n]{0,200}$/;
const MARKUP_STRAY_RE = /[\uE200-\uE2FF]/g;

export function stripModelMarkup(text: string): string {
  if (!/[\uE200-\uE2FF]/.test(text)) return text;
  return text
    .replace(MARKUP_SPAN_RE, "")
    .replace(MARKUP_UNCLOSED_TAIL_RE, "")
    .replace(MARKUP_STRAY_RE, "");
}

/**
 * Splits raw assistant markdown into a sequence of rendered-HTML chunks and
 * citation clusters. A "cluster" is one or more [Title](url) links that
 * appeared back-to-back in the source (the model citing multiple sources
 * for the same claim) — those collapse into a single interactive badge
 * rather than a string of long raw links.
 */
export function parseMessageIntoSegments(rawText: string): MessageSegment[] {
  const text = stripModelMarkup(rawText);
  const matches = [...text.matchAll(CITATION_RE)];
  if (matches.length === 0) {
    return [{ type: "html", html: renderMarkdown(text) }];
  }

  type Cluster = { start: number; end: number; sources: CitationSource[] };
  const clusters: Cluster[] = [];
  for (const m of matches) {
    const start = m.index!;
    const end = start + m[0].length;
    const source = { title: m[1], url: m[2] };
    const prev = clusters[clusters.length - 1];
    if (prev) {
      const gap = text.slice(prev.end, start);
      if (/^[\s,;]*$/.test(gap)) {
        prev.end = end;
        prev.sources.push(source);
        continue;
      }
    }
    clusters.push({ start, end, sources: [source] });
  }

  // Build a version of the text with each cluster replaced by a unique
  // token, so markdown rendering (tables, lists, etc.) still works around
  // it, then split the rendered HTML back apart on those same tokens.
  let tokenized = "";
  let cursor = 0;
  clusters.forEach((c, i) => {
    tokenized += text.slice(cursor, c.start);
    tokenized += `${TOKEN_CHAR}${i}${TOKEN_CHAR}`;
    cursor = c.end;
  });
  tokenized += text.slice(cursor);

  const html = renderMarkdown(tokenized);
  const tokenRe = new RegExp(`${TOKEN_CHAR}(\\d+)${TOKEN_CHAR}`, "g");
  const segments: MessageSegment[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(html))) {
    if (m.index > last) segments.push({ type: "html", html: html.slice(last, m.index) });
    segments.push({ type: "citation", sources: clusters[Number(m[1])].sources });
    last = m.index + m[0].length;
  }
  if (last < html.length) segments.push({ type: "html", html: html.slice(last) });
  return segments;
}

function renderMarkdown(text: string): string {
  // Replace /api/generated/ relative links with absolute-looking ones so
  // DOMPurify doesn't strip the href. We use a data-generated marker so
  // AssistantMessage can detect and intercept the click.
  const preprocessed = text.replace(
    GENERATED_LINK_RE,
    (_, label, url) => `[${label}](${url.trim()})`,
  );
  const raw = marked.parse(preprocessed, { async: false, gfm: true }) as string;
  return DOMPurify.sanitize(raw, {
    ALLOWED_TAGS,
    ALLOWED_ATTR,
    ALLOW_DATA_ATTR: false,
    ALLOW_ARIA_ATTR: false,
    // Allow relative /api/ hrefs
    ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto|ftp|tel):|[^a-z]|[a-z+.-]+(?:[^a-z+.\-:]|$)|\/api\/)/i,
  });
}