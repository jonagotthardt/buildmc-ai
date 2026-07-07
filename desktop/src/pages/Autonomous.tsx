import { Bot, Play, Square, Activity, Globe, BookOpen, Database, Cpu, Clock } from "lucide-react";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

export function Autonomous() {
  const { autonomous, config, error, loading, startAction } = useAppStatus();
  const autoConfig = config?.autonomous || {};

  const startAutonomous = () => startAction("autonomous-start", () => api.startAutonomous());
  const stopAutonomous = () => startAction("autonomous-stop", () => api.stopAutonomous());

  const phase = autonomous?.running
    ? autonomous.phase === "error"
      ? "error"
      : autonomous.phase || "running"
    : "idle";

  const stats = [
    { icon: Activity, label: "Cycle", value: autonomous?.cycle || 0 },
    { icon: Globe, label: "Pages Crawled", value: autonomous?.pages_crawled || 0 },
    { icon: BookOpen, label: "Researches", value: autonomous?.researches_done || 0 },
    { icon: Database, label: "KB Chunks", value: autonomous?.chunks_total || 0 },
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold flex items-center gap-2"><Bot size={24} /> Autonomous Mode</h2>
        {autonomous?.running ? (
          <button onClick={stopAutonomous} disabled={loading["autonomous-stop"]} className="btn-danger flex items-center gap-2">
            {loading["autonomous-stop"] ? <span className="animate-spin">⏳</span> : <Square size={16} />}
            Stop Autonomous
          </button>
        ) : (
          <button onClick={startAutonomous} disabled={loading["autonomous-start"]} className="btn-primary flex items-center gap-2">
            {loading["autonomous-start"] ? <span className="animate-spin">⏳</span> : <Play size={16} />}
            Start Autonomous
          </button>
        )}
      </div>

      {error && <div className="card bg-red-900/30 text-red-300 text-sm">{error}</div>}

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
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
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2"><Clock size={18} /> Status</h3>
        <div className="space-y-2 text-sm">
          <p>State: <span className={autonomous?.running ? "text-green-400" : "text-gray-400"}>{autonomous?.running ? "Running" : "Idle"}</span></p>
          <p>Phase: <span className={phase === "error" ? "text-red-400" : phase === "train" ? "text-orange-400" : "text-brand-300"}>{phase === "train" ? "training" : phase === "crawl" || phase === "ingest" || phase === "research" || phase === "dataset" ? "collecting" : phase}</span></p>
          {autonomous?.phase === "crawl" && autonomous?.current_topic && (
            <div className="mt-2 text-sm">
              <p className="text-gray-400">Currently crawling</p>
              <p className="text-brand-300">{autonomous.current_topic}</p>
              {autonomous?.current_title && <p>{autonomous.current_title}</p>}
              {autonomous?.current_url && <p className="text-xs text-gray-500 truncate">{autonomous.current_url}</p>}
            </div>
          )}
          {autonomous?.last_crawl && <p>Last Crawl: {autonomous.last_crawl}</p>}
          {autonomous?.last_research && <p>Last Research: {autonomous.last_research}</p>}
          {autonomous?.last_training && <p>Last Training: {autonomous.last_training}</p>}
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2"><Cpu size={18} /> Configuration</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm">
          <div className="bg-dark-700 rounded-lg p-3">
            <p className="text-gray-400">Interval</p>
            <p className="font-semibold">{autoConfig.interval_minutes || 5} minutes</p>
          </div>
          <div className="bg-dark-700 rounded-lg p-3">
            <p className="text-gray-400">Topics per Cycle</p>
            <p className="font-semibold">{autoConfig.topics_per_cycle || 3}</p>
          </div>
          <div className="bg-dark-700 rounded-lg p-3">
            <p className="text-gray-400">Training</p>
            <p className="font-semibold">Every {autoConfig.train_every_n_cycles || 5} cycles</p>
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Live Log</h3>
        <div className="h-64 overflow-y-auto text-xs font-mono space-y-1 bg-dark-900 rounded-lg p-3">
          {(autonomous?.log || []).length === 0 ? (
            <p className="text-gray-500">No activity yet.</p>
          ) : (
            autonomous.log.map((line: string, i: number) => (
              <div key={i} className="text-gray-300">{line}</div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
