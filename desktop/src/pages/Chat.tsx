import { useState, useRef, useEffect } from "react";
import { Send, ThumbsUp, ThumbsDown } from "lucide-react";
import { api } from "../lib/api";

export function Chat() {
  const [messages, setMessages] = useState<any[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = async () => {
    if (!input.trim()) return;
    const userMsg = { role: "user", content: input };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);
    try {
      const res = await api.chat([...messages, userMsg]);
      setMessages((prev) => [...prev, { role: "assistant", content: res.reply }]);
    } catch (e) {
      setMessages((prev) => [...prev, { role: "assistant", content: "Error: could not reach AI engine." }]);
    } finally {
      setLoading(false);
    }
  };

  const sendFeedback = async (index: number, positive: boolean) => {
    const entry = {
      messages,
      response: messages[index]?.content,
      positive,
      timestamp: new Date().toISOString(),
    };
    await api.saveFeedback(entry).catch(() => {});
  };

  return (
    <div className="flex flex-col h-[calc(100vh-3rem)]">
      <h2 className="text-2xl font-bold mb-4">Chat</h2>
      <div className="flex-1 card overflow-y-auto mb-4 space-y-3">
        {messages.length === 0 && (
          <p className="text-gray-500 text-center mt-10">Start a conversation with your trained BuildMC AI model.</p>
        )}
        {messages.map((msg, i) => (
          <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
            <div className={`max-w-[80%] rounded-lg px-4 py-2 ${msg.role === "user" ? "bg-brand-600" : "bg-dark-700"}`}>
              <p className="text-sm whitespace-pre-wrap">{msg.content}</p>
              {msg.role === "assistant" && (
                <div className="flex gap-2 mt-2 justify-end">
                  <button onClick={() => sendFeedback(i, true)} className="text-gray-400 hover:text-green-400">
                    <ThumbsUp size={14} />
                  </button>
                  <button onClick={() => sendFeedback(i, false)} className="text-gray-400 hover:text-red-400">
                    <ThumbsDown size={14} />
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="flex justify-start">
            <div className="bg-dark-700 rounded-lg px-4 py-2 text-sm text-gray-400">Thinking...</div>
          </div>
        )}
        <div ref={bottomRef}></div>
      </div>

      <div className="flex gap-2">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask something about Minecraft..."
          className="input flex-1"
          onKeyDown={(e) => e.key === "Enter" && send()}
        />
        <button onClick={send} disabled={loading} className="btn-primary flex items-center gap-2">
          <Send size={16} /> Send
        </button>
      </div>
    </div>
  );
}
