import { useState } from "react";
import { HelpCircle, Send, Loader2 } from "lucide-react";
import { api } from "../lib/api";

export function AskAI() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<{ role: string; content: string }[]>([
    { role: "assistant", content: "Ich kann dir sagen, was ich über Minecraft gelernt habe. Frag mich einfach!" },
  ]);
  const [loading, setLoading] = useState(false);

  const send = async () => {
    if (!input.trim() || loading) return;
    const userMsg = { role: "user", content: input.trim() };
    setMessages((m) => [...m, userMsg]);
    setInput("");
    setLoading(true);

    try {
      // First try to answer from knowledge base
      const kbRes = await api.searchKb(userMsg.content);
      const kbResults = kbRes.results || [];
      let context = "";
      if (kbResults.length > 0) {
        context = "Basierend auf meinem Wissen:\n" + kbResults.slice(0, 3).map((r: any) => r.text).join("\n\n");
      }

      // Then ask the model with context
      const chatMessages = [
        { role: "system", content: "Du bist BuildMC AI, ein Minecraft-Assistent. Nutze das folgende Wissen, um die Frage zu beantworten. Wenn du es nicht weißt, sag es ehrlich." + (context ? "\n\n" + context : "") },
        userMsg,
      ];
      const res = await api.chat(chatMessages);
      setMessages((m) => [...m, { role: "assistant", content: res.reply || "Keine Antwort erhalten." }]);
    } catch (e: any) {
      setMessages((m) => [...m, { role: "assistant", content: "Fehler: " + (e.message || "Unbekannter Fehler") }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6 h-full flex flex-col">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold flex items-center gap-2"><HelpCircle size={24} /> Ask AI</h2>
      </div>

      <div className="card flex-1 flex flex-col min-h-[400px]">
        <div className="flex-1 overflow-y-auto space-y-3 mb-4 pr-2">
          {messages.map((m, i) => (
            <div key={i} className={`p-3 rounded-lg text-sm ${m.role === "user" ? "bg-brand-600/20 ml-8" : "bg-dark-700 mr-8"}`}>
              <p className="text-xs text-gray-400 mb-1">{m.role === "user" ? "You" : "BuildMC AI"}</p>
              <p className="whitespace-pre-wrap">{m.content}</p>
            </div>
          ))}
          {loading && <div className="p-3 rounded-lg bg-dark-700 mr-8 text-sm flex items-center gap-2"><Loader2 size={16} className="animate-spin" /> Thinking...</div>}
        </div>
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && send()}
            placeholder="Was weißt du über Redstone Comparator?"
            className="input flex-1"
          />
          <button onClick={send} disabled={loading} className="btn-primary flex items-center gap-2">
            {loading ? <Loader2 size={16} className="animate-spin" /> : <Send size={16} />}
            Send
          </button>
        </div>
      </div>
    </div>
  );
}
