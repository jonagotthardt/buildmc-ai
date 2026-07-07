import { Activity, BookOpen, Database, Cpu, HardDrive, Server, Calendar, Loader2, Bot, Square, ArrowRight } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAppStatus } from "../lib/AppStatusContext";
import { api } from "../lib/api";

export function Dashboard() {
  const { status, system, logs, autonomous, crawl, error, reachable, loading, startAction } = useAppStatus();
  const navigate = useNavigate();

  const startApi = () => startAction("dashboard-start-api", () => api.startLocalApiServer() as Promise<{ pid: number }>);
  const startScheduler = () => startAction("dashboard-start-scheduler", () => api.startLocalScheduler() as Promise<{ pid: number }>);
  const openTraining = () => navigate("/training");
  const startAutonomous = () => startAction("dashboard-start-autonomous", () => api.startAutonomous());
  const stopAutonomous = () => startAction("dashboard-stop-autonomous", () => api.stopAutonomous());

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Dashboard</h2>
        <div className="flex items-center gap-2 text-sm">
          <span className={`w-2 h-2 rounded-full ${reachable ? "bg-green-500" : "bg-red-500"}`}></span>
          {reachable ? "Online" : "Offline"}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard icon={Activity} label="Scheduler Status" value={status?.scheduler || "unknown"} />
        <StatCard icon={Cpu} label="GPU" value={system?.gpu_name || "unknown"} />
        <StatCard icon={Database} label="KB Entries" value={status?.kb_entries?.toString() || "0"} />
        <StatCard icon={BookOpen} label="SFT Examples" value={status?.sft_examples?.toString() || "0"} />
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Windows Services</h3>
        <div className="flex flex-wrap gap-2">
          <button onClick={startApi} disabled={loading["dashboard-start-api"]} className="btn-primary flex items-center gap-2">
            {loading["dashboard-start-api"] ? <Loader2 size={16} className="animate-spin" /> : <Server size={16} />}
            Start API Server
          </button>
          <button onClick={startScheduler} disabled={loading["dashboard-start-scheduler"]} className="btn-primary flex items-center gap-2">
            {loading["dashboard-start-scheduler"] ? <Loader2 size={16} className="animate-spin" /> : <Calendar size={16} />}
            Start Scheduler
          </button>
          <button onClick={openTraining} className="btn-secondary flex items-center gap-2">
            <ArrowRight size={16} />
            Open Training
          </button>
          {autonomous?.running ? (
            <button onClick={stopAutonomous} disabled={loading["dashboard-stop-autonomous"]} className="btn-danger flex items-center gap-2">
              {loading["dashboard-stop-autonomous"] ? <Loader2 size={16} className="animate-spin" /> : <Square size={16} />}
              Stop Autonomous Mode
            </button>
          ) : (
            <button onClick={startAutonomous} disabled={loading["dashboard-start-autonomous"]} className="btn-primary flex items-center gap-2">
              {loading["dashboard-start-autonomous"] ? <Loader2 size={16} className="animate-spin" /> : <Bot size={16} />}
              Start Autonomous Mode
            </button>
          )}
        </div>
        {error && <p className="mt-4 text-sm text-red-400">{error}</p>}
      </div>

      {autonomous?.running && (
        <div className="card border-l-4 border-brand-500">
          <h3 className="text-lg font-semibold mb-2 flex items-center gap-2">
            <Bot size={18} /> Autonomous Mode Active
          </h3>
          <p className="text-sm text-brand-300 mb-3">
            Phase: <span className="font-semibold">{autonomous.phase || "running"}</span>
          </p>
          <p className="text-xs text-gray-400 mb-3">
            {autonomous.phase === "crawl" && "Crawling sources and following links..."}
            {autonomous.phase === "ingest" && "Reading new pages into the knowledge base..."}
            {autonomous.phase === "research" && "Running deep research on selected topics..."}
            {autonomous.phase === "dataset" && "Generating training examples from research..."}
            {autonomous.phase === "train" && "Training the next model iteration..."}
            {autonomous.phase === "idle" && "Waiting for the next cycle..."}
          </p>
          {(autonomous.phase === "crawl" || crawl?.running) && (
            <div className="mb-3 text-sm bg-dark-800 rounded-lg p-3">
              <p className="text-gray-400 mb-1">Currently crawling</p>
              {crawl.current_topic && <p className="font-medium">{crawl.current_topic}</p>}
              {crawl.current_title && <p className="text-brand-300 mt-1">{crawl.current_title}</p>}
              {crawl.current_url && <p className="text-xs text-gray-500 truncate mt-1">{crawl.current_url}</p>}
              {!crawl.current_topic && !crawl.current_url && <p className="text-gray-400">Preparing next source...</p>}
            </div>
          )}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm mb-3">
            <div>
              <p className="text-gray-400">Cycle</p>
              <p className="font-semibold">{autonomous.cycle || 0}</p>
            </div>
            <div>
              <p className="text-gray-400">Pages Crawled</p>
              <p className="font-semibold">{autonomous.pages_crawled || 0}</p>
            </div>
            <div>
              <p className="text-gray-400">Researches</p>
              <p className="font-semibold">{autonomous.researches_done || 0}</p>
            </div>
            <div>
              <p className="text-gray-400">KB Chunks</p>
              <p className="font-semibold">{autonomous.chunks_total || 0}</p>
            </div>
          </div>
          <div className="h-32 overflow-y-auto text-xs font-mono space-y-1">
            {(autonomous.log || []).length === 0 ? (
              <p className="text-gray-500">Waiting for first cycle...</p>
            ) : (
              autonomous.log.map((line: string, i: number) => (
                <div key={i} className="text-gray-300">{line}</div>
              ))
            )}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <HardDrive size={18} />
            System
          </h3>
          {system ? (
            <div className="space-y-2 text-sm">
              <p>CPU: {system.cpu_percent?.toFixed(1)}%</p>
              <p>RAM: {system.ram_used_gb?.toFixed(1)} / {system.ram_total_gb?.toFixed(1)} GB</p>
              <p>GPU: {system.gpu_name}</p>
              <p>VRAM: {system.vram_used_gb?.toFixed(2)} / {system.vram_total_gb?.toFixed(2)} GB</p>
            </div>
          ) : (
            <p className="text-gray-400">Loading...</p>
          )}
        </div>

        <div className="card">
          <h3 className="text-lg font-semibold mb-4">Recent Logs</h3>
          <div className="h-48 overflow-y-auto text-xs font-mono space-y-1">
            {logs.map((line, i) => (
              <div key={i} className="text-gray-300">{line}</div>
            ))}
            {logs.length === 0 && <p className="text-gray-500">No logs yet</p>}
          </div>
        </div>
      </div>
    </div>
  );
}

function StatCard({ icon: Icon, label, value }: { icon: any; label: string; value: string }) {
  return (
    <div className="card">
      <div className="flex items-center gap-3 mb-2">
        <Icon size={20} className="text-brand-400" />
        <span className="text-gray-400 text-sm">{label}</span>
      </div>
      <div className="text-xl font-semibold truncate">{value}</div>
    </div>
  );
}
