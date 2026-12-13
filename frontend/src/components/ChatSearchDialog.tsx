import { useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import * as Dialog from "@radix-ui/react-dialog";
import { Search, X } from "lucide-react";
import { searchThreads } from "../api";

export function ChatSearchDialog({
  onClose,
  onSelect,
}: {
  onClose: () => void;
  onSelect: (id: string) => void;
}) {
  const [input, setInput] = useState("");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const result = useQuery({
    queryKey: ["chat-search", query, offset],
    queryFn: ({ signal }) => searchThreads(query, offset, signal),
    enabled: Boolean(query),
    staleTime: 0,
    gcTime: 0,
    retry: 1,
  });

  return (
    <Dialog.Root open onOpenChange={(open) => { if (!open) onClose(); }}>
      <Dialog.Portal>
        <Dialog.Overlay className="chat-search-overlay" />
        <Dialog.Content
          className="chat-search-dialog"
          onOpenAutoFocus={(e) => { e.preventDefault(); inputRef.current?.focus(); }}
        >
          <div className="chat-search-heading">
            <Dialog.Title>Search chats</Dialog.Title>
            <Dialog.Close asChild>
              <button className="icon-button" aria-label="Close search"><X size={20} /></button>
            </Dialog.Close>
          </div>
          <Dialog.Description>Find a conversation by its title or anything said in it.</Dialog.Description>
          <form
            className="chat-search-form"
            onSubmit={(e) => {
              e.preventDefault();
              setOffset(0);
              const value = input.trim();
              if (value === query) void result.refetch();
              else setQuery(value);
            }}
          >
            <input
              ref={inputRef}
              aria-label="Search titles and messages"
              placeholder="Search titles and messages…"
              maxLength={200}
              value={input}
              onChange={(e) => setInput(e.target.value)}
            />
            <button className="btn btn-primary" type="submit" disabled={!input.trim()}>
              <Search size={16} /> Search
            </button>
          </form>
          <div className="chat-search-results" aria-busy={result.isFetching}>
            {!query && <p className="chat-search-empty">Enter a word or phrase, then press Enter to search.</p>}
            {query && result.isFetching && <p role="status">Searching your chats…</p>}
            {query && result.isError && (
              <div role="alert">
                Search could not load. Please try again.
                <button className="btn" onClick={() => void result.refetch()}>Retry search</button>
              </div>
            )}
            {query && result.data && !result.isFetching && (
              <>
                <p role="status">
                  {result.data.results.length
                    ? `${result.data.results.length} ${result.data.results.length === 1 ? "conversation" : "conversations"} on this page`
                    : "No matching chats. Try another word or phrase."}
                </p>
                <ul>
                  {result.data.results.map((thread) => (
                    <li key={thread.thread_id}>
                      <button className="chat-search-result" onClick={() => onSelect(thread.thread_id)}>
                        <strong>{thread.title || "Untitled chat"}</strong>
                        <span className="chat-search-match">Matched {thread.match_type}</span>
                        <span>{thread.snippet}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                {(offset > 0 || result.data.hasMore) && (
                  <div className="chat-search-pagination">
                    <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>
                      Previous results
                    </button>
                    <button className="btn" disabled={!result.data.hasMore} onClick={() => setOffset(offset + 50)}>
                      Next results
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
