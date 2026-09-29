import { useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { CitationSource } from "../citations";

/**
 * The badge shown inline after a claim. One source -> a small numbered
 * chip that's just a link. Multiple sources for the same claim -> hovering
 * (or focusing, for keyboard users) opens a real card with left/right
 * arrows to page through them — actual React state, not a CSS-only hack,
 * so it genuinely supports click-through and keyboard navigation.
 */
export function CitationBadge({ sources, index }: { sources: CitationSource[]; index: number }) {
  const [open, setOpen] = useState(false);
  const [cursor, setCursor] = useState(0);

  if (sources.length === 1) {
    return (
      <a
        className="cite-badge cite-badge-single"
        href={sources[0].url}
        target="_blank"
        rel="noreferrer"
        title={sources[0].title}
      >
        {index}
      </a>
    );
  }

  const current = sources[cursor];

  return (
    <span
      className="cite-badge cite-badge-multi"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
      tabIndex={0}
    >
      {index}
      <sup className="cite-count">+{sources.length - 1}</sup>
      {open && (
        <span className="cite-popover" role="dialog">
          <span className="cite-popover-head">
            <button
              type="button"
              className="cite-arrow"
              disabled={sources.length < 2}
              onClick={(e) => {
                e.preventDefault();
                setCursor((c) => (c - 1 + sources.length) % sources.length);
              }}
              aria-label="Previous source"
            >
              <ChevronLeft size={14} />
            </button>
            <span className="cite-position">
              {cursor + 1} / {sources.length}
            </span>
            <button
              type="button"
              className="cite-arrow"
              disabled={sources.length < 2}
              onClick={(e) => {
                e.preventDefault();
                setCursor((c) => (c + 1) % sources.length);
              }}
              aria-label="Next source"
            >
              <ChevronRight size={14} />
            </button>
          </span>
          <a
            className="cite-popover-link"
            href={current.url}
            target="_blank"
            rel="noreferrer"
          >
            {current.title}
          </a>
        </span>
      )}
    </span>
  );
}