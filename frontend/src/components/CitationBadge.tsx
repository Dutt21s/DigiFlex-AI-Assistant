import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { CitationSource } from "../citations";

// How long the popover stays after the pointer leaves badge and popover, so a
// slightly wandering pointer doesn't close it (DFX-112).
const CLOSE_DELAY_MS = 250;

/**
 * The badge shown inline after a claim. One source -> a small numbered
 * chip that's just a link. Multiple sources for the same claim -> a button
 * that opens a card with ‹ / › to page through them and a link to each.
 *
 * The card stays open while the pointer or keyboard focus is anywhere in
 * the badge or the card (DFX-112): an invisible bridge covers the gap
 * between them, leaving starts a short close delay, and moving focus into
 * the card doesn't count as leaving. Escape closes it and returns focus to
 * the badge. The card opens below the badge, or right-aligned, when the
 * chat's scroll area would clip it.
 */
export function CitationBadge({ sources, index }: { sources: CitationSource[]; index: number }) {
  const [open, setOpen] = useState(false);
  const [cursor, setCursor] = useState(0);
  const rootRef = useRef<HTMLSpanElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const closeTimer = useRef<number | undefined>(undefined);
  const cardRef = useRef<HTMLSpanElement>(null);
  // Escape puts focus back on the badge; that focus must not reopen the card.
  const suppressFocusOpen = useRef(false);
  const [placement, setPlacement] = useState({ below: false, alignRight: false });

  const cancelClose = () => window.clearTimeout(closeTimer.current);
  const show = () => { cancelClose(); setOpen(true); };
  const closeSoon = () => {
    cancelClose();
    closeTimer.current = window.setTimeout(() => setOpen(false), CLOSE_DELAY_MS);
  };
  useEffect(() => cancelClose, []);

  // Keep the card inside the nearest ancestor that clips (or the window).
  useLayoutEffect(() => {
    if (!open) {
      setPlacement({ below: false, alignRight: false });
      return;
    }
    const card = cardRef.current;
    if (!card) return;
    const clip = clippingRect(card);
    const rect = card.getBoundingClientRect();
    setPlacement((p) => ({
      below: p.below || rect.top < clip.top,
      alignRight: p.alignRight || rect.right > clip.right,
    }));
  }, [open]);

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
  const step = (delta: number) => setCursor((c) => (c + delta + sources.length) % sources.length);

  return (
    <span
      ref={rootRef}
      className="cite-badge cite-badge-multi"
      onMouseEnter={show}
      onMouseLeave={closeSoon}
      onFocus={() => {
        if (suppressFocusOpen.current) suppressFocusOpen.current = false;
        else show();
      }}
      onBlur={(e) => {
        // Focus moving to the card's own buttons or link isn't leaving.
        if (!rootRef.current?.contains(e.relatedTarget as Node | null)) {
          cancelClose();
          setOpen(false);
        }
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape" && open) {
          e.stopPropagation();
          cancelClose();
          setOpen(false);
          suppressFocusOpen.current = true;
          triggerRef.current?.focus();
          suppressFocusOpen.current = false; // in case focus didn't move
        }
      }}
    >
      <button
        ref={triggerRef}
        type="button"
        className="cite-trigger"
        aria-expanded={open}
        aria-label={`Citation ${index}: ${sources.length} sources`}
        onClick={show}
      >
        {index}
        <sup className="cite-count" aria-hidden="true">+{sources.length - 1}</sup>
      </button>
      {open && (
        // The bridge: the card's transparent padding meets the badge, so the
        // pointer never crosses empty space on its way up.
        <span
          className={`cite-popover-bridge${placement.below ? " is-below" : ""}${placement.alignRight ? " is-right" : ""}`}
        >
          <span ref={cardRef} className="cite-popover" role="group" aria-label={`Sources for citation ${index}`}>
            <span className="cite-popover-head">
              <button type="button" className="cite-arrow" onClick={() => step(-1)} aria-label="Previous source">
                <ChevronLeft size={14} />
              </button>
              <span className="cite-position" aria-live="polite">
                {cursor + 1} / {sources.length}
              </span>
              <button type="button" className="cite-arrow" onClick={() => step(1)} aria-label="Next source">
                <ChevronRight size={14} />
              </button>
            </span>
            <a className="cite-popover-link" href={current.url} target="_blank" rel="noreferrer">
              {current.title}
            </a>
          </span>
        </span>
      )}
    </span>
  );
}

/** The visible box of the nearest ancestor that clips its overflow. */
function clippingRect(el: HTMLElement): { top: number; right: number } {
  for (let node = el.parentElement; node; node = node.parentElement) {
    const style = getComputedStyle(node);
    if (style.overflowX !== "visible" || style.overflowY !== "visible") return node.getBoundingClientRect();
  }
  return { top: 0, right: window.innerWidth };
}
