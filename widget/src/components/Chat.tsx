import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatReply, clearToken, sendChat } from "../api";

interface Message {
  role: "user" | "assistant";
  content: string;
  toolsUsed?: string[];
}

interface Props {
  token: string;
  greeting: string;
  primaryColor: string;
  onSignOut: () => void;
}

// One conversation per widget mount. Tying it to the JWT timestamp
// keeps it stable across re-renders without involving the URL.
function newConversationId(): string {
  return `widget-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function Chat({ token, greeting, primaryColor, onSignOut }: Props) {
  const [conversationId] = useState(newConversationId);
  const [messages, setMessages] = useState<Message[]>([
    { role: "assistant", content: greeting },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const listRef = useRef<HTMLDivElement>(null);

  // Auto-scroll on new message.
  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, busy]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || busy) return;

    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setBusy(true);
    setError(null);

    try {
      const reply: ChatReply = await sendChat(token, conversationId, trimmed);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: reply.response,
          toolsUsed: reply.tools_used,
        },
      ]);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";
      // Auth failures from the backend look like 401s; the simplest
      // recovery is to bounce back to the login screen.
      if (/^Authentication/i.test(message) || /401/.test(message)) {
        clearToken();
        onSignOut();
        return;
      }
      setError(message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mcopilot-chat">
      <div className="mcopilot-messages" ref={listRef}>
        {messages.map((m, i) => (
          <div key={i} className={`mcopilot-bubble mcopilot-bubble-${m.role}`}>
            <div className="mcopilot-bubble-text">{m.content}</div>
            {m.toolsUsed && m.toolsUsed.length > 0 && (
              <div className="mcopilot-tools">
                tools: {m.toolsUsed.join(", ")}
              </div>
            )}
          </div>
        ))}
        {busy && (
          <div className="mcopilot-bubble mcopilot-bubble-assistant mcopilot-typing">
            <span /> <span /> <span />
          </div>
        )}
      </div>
      {error && <div className="mcopilot-error">{error}</div>}
      <form className="mcopilot-composer" onSubmit={onSubmit}>
        <input
          type="text"
          placeholder="Ask the copilot…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={busy}
        />
        <button
          type="submit"
          disabled={busy || !input.trim()}
          style={{ backgroundColor: primaryColor }}
        >
          Send
        </button>
      </form>
    </div>
  );
}
