import { useEffect, useState } from "react";
import { Search, FileText, List, BookOpen, ChevronDown, ChevronRight, RotateCcw, Loader2 } from "lucide-react";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

const STEPS = [
  { key: "planning", label: "Planning" },
  { key: "search", label: "Search" },
  { key: "reflection", label: "Reflection" },
  { key: "synthesizing", label: "Synthesis" },
  { key: "done", label: "Report" },
];

export function Research() {
  const { research, loading, error, startAction } = useAppStatus();
  const [topic, setTopic] = useState("");
  const [depth, setDepth] = useState(3);
  const [result, setResult] = useState<string>("");
  const [plan, setPlan] = useState<any[]>([]);
  const [catalog, setCatalog] = useState<any[]>([]);
  const [openCategory, setOpenCategory] = useState<string | null>(null);

  useEffect(() => {
    api.getResearchPlan().then((p) => setPlan(p?.plan || [])).catch(() => {});
    api.getResearchCatalog().then((c) => setCatalog(c?.catalog || [])).catch(() => {});
  }, []);

  useEffect(() => {
    if (research?.result && research.result !== result) {
      setResult(research.result);
    }
  }, [research?.result]);

  const start = async () => {
    setResult("");
    await startAction("research-start", () => api.startResearch(topic, depth));
  };

  const startAuto = async () => {
    setTopic("auto");
    setResult("");
    await startAction("research-start", () => api.startResearch("auto", depth));
  };

  const reset = async () => {
    await startAction("research-reset", () => api.resetResearch());
    setResult("");
  };

  const toggleCategory = (name: string) => {
    setOpenCategory(openCategory === name ? null : name);
  };

  const currentStepIndex = research?.step
    ? STEPS.findIndex((s) => research.step.startsWith(s.key) || research.step === s.key)
    : -1;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">Deep Research</h2>
          <p className="text-gray-400 text-sm">
            Agentischer Plan → lokale KB-Suche → Selbstreflexion → Report mit Quellen.
          </p>
        </div>
        {research?.running && (
          <div className="flex items-center gap-2 text-sm text-brand-300">
            <Loader2 size={16} className="animate-spin" />
            Researching...
          </div>
        )}
      </div>

      {error && <div className="card bg-red-900/30 text-red-300 text-sm">{error}</div>}

      <div className="card">
        <div className="flex gap-2 mb-4">
          <input
            type="text"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="z. B. Redstone Comparator in Minecraft"
            className="input flex-1"
            onKeyDown={(e) => e.key === "Enter" && start()}
          />
          <select
            value={depth}
            onChange={(e) => setDepth(Number(e.target.value))}
            className="input"
          >
            <option value={2}>Light (2)</option>
            <option value={3}>Standard (3)</option>
            <option value={5}>Deep (5)</option>
          </select>
          <button
            onClick={start}
            disabled={loading["research-start"] || research?.running}
            className="btn-primary flex items-center gap-2"
          >
            {loading["research-start"] ? <Loader2 size={16} className="animate-spin" /> : <Search size={16} />}
            {loading["research-start"] ? "Starting..." : "Start"}
          </button>
          <button
            onClick={startAuto}
            disabled={loading["research-start"] || research?.running}
            className="btn-secondary flex items-center gap-2"
            title="Pick next topic from the research catalog automatically"
          >
            <List size={16} /> Auto
          </button>
        </div>

        {research?.topic && (
          <div className="mb-4 text-sm">
            <p className="text-gray-400">Current topic</p>
            <p className="font-medium text-brand-300">{research.topic}</p>
          </div>
        )}

        <div className="mb-4">
          <div className="flex justify-between text-xs text-gray-400 mb-1">
            {STEPS.map((s, i) => (
              <span key={s.key} className={i <= currentStepIndex ? "text-brand-300" : ""}>
                {s.label}
              </span>
            ))}
          </div>
          <div className="w-full bg-dark-700 h-2 rounded">
            <div
              className="bg-brand-500 h-2 rounded transition-all"
              style={{ width: `${research?.progress || 0}%` }}
            ></div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card">
          <h3 className="text-lg font-semibold mb-3 flex items-center gap-2">
            <List size={18} /> Live Log
          </h3>
          <div className="h-48 overflow-y-auto text-xs font-mono space-y-1">
            {(research?.log || []).length === 0 ? (
              <p className="text-gray-500">No research log yet.</p>
            ) : (
              research.log.map((line: string, i: number) => (
                <div key={i} className="text-gray-300">{line}</div>
              ))
            )}
          </div>
        </div>

        <div className="card">
          <h3 className="text-lg font-semibold mb-3 flex items-center gap-2">
            <BookOpen size={18} /> Sources
          </h3>
          <div className="h-48 overflow-y-auto space-y-2">
            {(research?.sources || []).length === 0 ? (
              <p className="text-gray-500 text-sm">No sources collected yet.</p>
            ) : (
              research.sources.map((src: any, i: number) => (
                <div key={i} className="bg-dark-700 rounded p-2 text-sm">
                  <p className="text-brand-300 font-medium">{src.title || "Untitled"}</p>
                  <p className="text-xs text-gray-500">{src.source || "unknown"}</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-3 flex items-center gap-2">
          <List size={18} /> Autonomous Research Plan
        </h3>
        <div className="space-y-2 max-h-48 overflow-y-auto">
          {plan.map((p, i) => (
            <div key={i} className="bg-dark-700 rounded p-2 text-sm">
              <span className="text-brand-300 font-medium">{p.category}</span>
              <span className="text-gray-400"> → {p.topic}</span>
              <span className="text-xs text-gray-500 ml-2">({p.priority})</span>
            </div>
          ))}
          {plan.length === 0 && <p className="text-gray-500 text-sm">No active plan</p>}
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-3 flex items-center gap-2">
          <BookOpen size={18} /> Research Catalog
        </h3>
        <div className="space-y-2 max-h-80 overflow-y-auto">
          {catalog.map((cat, i) => (
            <div key={i} className="border border-dark-700 rounded">
              <button
                onClick={() => toggleCategory(cat.name)}
                className="w-full flex items-center justify-between p-2 text-sm hover:bg-dark-700"
              >
                <span className="font-medium">{cat.name}</span>
                <span className="text-gray-400 text-xs flex items-center gap-1">
                  {cat.priority} · {cat.topics?.length || 0} topics
                  {openCategory === cat.name ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                </span>
              </button>
              {openCategory === cat.name && (
                <div className="p-2 space-y-1 border-t border-dark-700">
                  {cat.topics?.map((t: any, j: number) => (
                    <div key={j} className="text-sm pl-2">
                      <span className="text-brand-300">{t.name}</span>
                      <p className="text-xs text-gray-500">{t.description}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
          {catalog.length === 0 && <p className="text-gray-500 text-sm">Loading catalog...</p>}
        </div>
      </div>

      {result && (
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold flex items-center gap-2">
              <FileText size={18} /> Research Report
            </h3>
            <button onClick={reset} disabled={loading["research-reset"]} className="btn-secondary flex items-center gap-2 text-sm">
              <RotateCcw size={14} /> Reset
            </button>
          </div>
          <div className="prose prose-invert max-w-none whitespace-pre-wrap text-sm">{result}</div>
        </div>
      )}
    </div>
  );
}
