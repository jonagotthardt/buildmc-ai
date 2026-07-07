import { useState } from "react";
import { Play, Square, Search, Loader2 } from "lucide-react";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

export function Crawling() {
  const { crawl, status, loading, error, startAction } = useAppStatus();
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<any[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  const startCrawl = () => startAction("crawl-start", () => api.startCrawl());
  const stopCrawl = () => startAction("crawl-stop", () => api.stopCrawl());

  const search = async () => {
    if (!query.trim()) return;
    setSearchLoading(true);
    setSearchError(null);
    try {
      const res = await api.searchKb(query);
      setResults(res.results || []);
    } catch (e: any) {
      setSearchError(e.message || "Search failed");
    } finally {
      setSearchLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Crawling & Knowledge Base</h2>
        <div className="flex gap-2">
          {crawl?.running ? (
            <button onClick={stopCrawl} disabled={loading["crawl-stop"]} className="btn-danger flex items-center gap-2">
              {loading["crawl-stop"] ? <Loader2 size={16} className="animate-spin" /> : <Square size={16} />}
              Stop Crawl
            </button>
          ) : (
            <button onClick={startCrawl} disabled={loading["crawl-start"]} className="btn-primary flex items-center gap-2">
              {loading["crawl-start"] ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
              Start Crawl
            </button>
          )}
        </div>
      </div>

      {(error || searchError) && <div className="card bg-red-900/30 text-red-300 text-sm">{error || searchError}</div>}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="card">
          <p className="text-gray-400 text-sm">Status</p>
          <p className="text-lg font-semibold">{crawl?.running ? "Running" : "Idle"}</p>
        </div>
        <div className="card">
          <p className="text-gray-400 text-sm">Pages Crawled</p>
          <p className="text-lg font-semibold">{crawl?.pages || 0}</p>
        </div>
        <div className="card">
          <p className="text-gray-400 text-sm">KB Chunks</p>
          <p className="text-lg font-semibold">{status?.kb_entries || 0}</p>
        </div>
      </div>

      {crawl?.running && (
        <div className="card border-l-4 border-brand-500">
          <p className="text-gray-400 text-sm mb-1">Currently crawling</p>
          {crawl?.current_topic && <p className="font-semibold">{crawl.current_topic}</p>}
          {crawl?.current_title && <p className="text-sm text-brand-300 mt-1">{crawl.current_title}</p>}
          {crawl?.current_url && <p className="text-xs text-gray-500 truncate mt-1">{crawl.current_url}</p>}
          {!crawl?.current_topic && !crawl?.current_url && <p className="text-sm text-gray-400">Preparing next source...</p>}
        </div>
      )}

      <div className="card">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <Search size={18} /> Search Knowledge Base
        </h3>
        <div className="flex gap-2 mb-4">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search for Minecraft topics..."
            className="input flex-1"
            onKeyDown={(e) => e.key === "Enter" && search()}
          />
          <button onClick={search} disabled={searchLoading} className="btn-primary flex items-center gap-2">
            {searchLoading ? <Loader2 size={16} className="animate-spin" /> : <Search size={16} />}
            Search
          </button>
        </div>
        <div className="space-y-2 max-h-96 overflow-y-auto">
          {results.map((r, i) => (
            <div key={i} className="bg-dark-700 rounded-lg p-3 text-sm">
              <p className="text-brand-300 font-medium">{r.source || "Unknown source"}</p>
              <p className="text-gray-300 mt-1">{r.text}</p>
            </div>
          ))}
          {results.length === 0 && !searchLoading && <p className="text-gray-500 text-sm">No results yet</p>}
        </div>
      </div>
    </div>
  );
}
