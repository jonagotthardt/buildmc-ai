import { useEffect, useState } from "react";
import { Library, Search, FileText, Database, Cpu, Globe, BookOpen, Bot, Eye } from "lucide-react";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

export function Knowledge() {
  const { status, autonomous, research } = useAppStatus();
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [totals, setTotals] = useState<any>(null);
  const [tab, setTab] = useState<"search" | "browse">("browse");
  const [browse, setBrowse] = useState<any[]>([]);
  const [browseTotal, setBrowseTotal] = useState(0);
  const [browseOffset, setBrowseOffset] = useState(0);
  const BROWSE_LIMIT = 100;

  useEffect(() => {
    api.getKbStats().then(setTotals).catch(() => setTotals({}));
    loadBrowse(0);
  }, []);

  const loadBrowse = async (offset: number) => {
    setLoading(true);
    try {
      const res = await api.browseKb(BROWSE_LIMIT, offset);
      setBrowse(res.results || []);
      setBrowseTotal(res.total || 0);
      setBrowseOffset(res.offset || 0);
    } catch (e) {
      setBrowse([]);
    } finally {
      setLoading(false);
    }
  };

  const search = async () => {
    if (!query.trim()) return;
    setLoading(true);
    try {
      const res = await api.searchKb(query);
      setResults(res.results || []);
    } catch (e) {
      setResults([]);
    } finally {
      setLoading(false);
    }
  };

  const stats = [
    { icon: Globe, label: "Pages Crawled", value: autonomous?.pages_crawled || status?.pages_crawled || 0 },
    { icon: Database, label: "KB Chunks", value: totals?.chunks || status?.kb_entries || 0 },
    { icon: BookOpen, label: "Researches", value: autonomous?.researches_done || research?.researches_done || 0 },
    { icon: FileText, label: "SFT Examples", value: status?.sft_examples || 0 },
    { icon: Cpu, label: "Models", value: status?.models || 0 },
    { icon: Bot, label: "Autonomous Cycles", value: autonomous?.cycle || 0 },
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold flex items-center gap-2"><Library size={24} /> Knowledge</h2>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
        {stats.map((s, i) => (
          <div key={i} className="card">
            <div className="flex items-center gap-2 mb-1 text-gray-400 text-sm">
              <s.icon size={16} />
              <span>{s.label}</span>
            </div>
            <p className="text-xl font-semibold">{s.value}</p>
          </div>
        ))}
      </div>

      <div className="card">
        <div className="flex items-center gap-4 mb-4 border-b border-dark-700">
          <button onClick={() => setTab("browse")} className={`pb-2 flex items-center gap-2 ${tab === "browse" ? "border-b-2 border-brand-400 text-white" : "text-gray-400"}`}>
            <Eye size={18} /> Browse Knowledge
          </button>
          <button onClick={() => setTab("search")} className={`pb-2 flex items-center gap-2 ${tab === "search" ? "border-b-2 border-brand-400 text-white" : "text-gray-400"}`}>
            <Search size={18} /> Search
          </button>
        </div>

        {tab === "search" && (
          <div className="flex gap-2 mb-4">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && search()}
              placeholder="Ask about Redstone, crash reports, mods..."
              className="input flex-1"
            />
            <button onClick={search} disabled={loading} className="btn-primary flex items-center gap-2">
              {loading ? <span className="animate-spin">⏳</span> : <Search size={16} />}
              Search
            </button>
          </div>
        )}

        <div className="space-y-3 max-h-[600px] overflow-y-auto">
          {tab === "browse" && browse.length === 0 && !loading && <p className="text-gray-500 text-sm">Knowledge base is empty. Start a crawl or research to populate it.</p>}
          {tab === "search" && results.length === 0 && !loading && <p className="text-gray-500 text-sm">No search results yet.</p>}

          {(tab === "browse" ? browse : results).map((r, i) => (
            <div key={i} className="bg-dark-700 rounded-lg p-4 text-sm border-l-4 border-brand-500">
              <p className="text-brand-300 font-semibold text-base">{r.title || r.source || "Unknown source"}</p>
              {r.url && <p className="text-xs text-gray-500 truncate mt-1">{r.url}</p>}
              <p className="text-gray-300 mt-2 leading-relaxed">{r.text}</p>
              {r.score !== undefined && <p className="text-xs text-gray-500 mt-2">Score: {r.score.toFixed(3)}</p>}
            </div>
          ))}
        </div>

        {tab === "browse" && browseTotal > BROWSE_LIMIT && (
          <div className="flex items-center justify-between mt-4 text-sm">
            <button onClick={() => loadBrowse(Math.max(0, browseOffset - BROWSE_LIMIT))} disabled={browseOffset === 0} className="btn-secondary">Previous</button>
            <span className="text-gray-400">{browseOffset + 1} - {Math.min(browseOffset + BROWSE_LIMIT, browseTotal)} of {browseTotal}</span>
            <button onClick={() => loadBrowse(browseOffset + BROWSE_LIMIT)} disabled={browseOffset + BROWSE_LIMIT >= browseTotal} className="btn-secondary">Next</button>
          </div>
        )}
      </div>
    </div>
  );
}
