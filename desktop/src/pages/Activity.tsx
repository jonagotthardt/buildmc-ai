import { Activity as ActivityIcon, Globe, Search, Cpu, Bot } from "lucide-react";
import { useAppStatus } from "../lib/AppStatusContext";

export function Activity() {
  const { autonomous, crawl, research, training } = useAppStatus();

  const items = [
    {
      icon: Bot,
      label: "Autonomous Agent",
      status: autonomous?.running ? "Running" : "Idle",
      detail: autonomous?.running ? `Cycle ${autonomous.cycle || 0}` : "Not running",
      color: autonomous?.running ? "text-green-400" : "text-gray-400",
    },
    {
      icon: Globe,
      label: "Crawler",
      status: crawl?.running ? "Running" : "Idle",
      detail: crawl?.running ? `Pages: ${crawl.pages || 0}` : "No active crawl",
      color: crawl?.running ? "text-green-400" : "text-gray-400",
    },
    {
      icon: Search,
      label: "Deep Research",
      status: research?.running ? "Running" : "Idle",
      detail: research?.running ? `Step: ${research.step || "-"} (${research.progress || 0}%)` : "No active research",
      color: research?.running ? "text-green-400" : "text-gray-400",
    },
    {
      icon: Cpu,
      label: "Training",
      status: training?.running ? "Running" : "Idle",
      detail: training?.running ? `PID ${training.pid || "-"}` : "No active training",
      color: training?.running ? "text-green-400" : "text-gray-400",
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold flex items-center gap-2"><ActivityIcon size={24} /> Activity</h2>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {items.map((item, i) => (
          <div key={i} className="card">
            <div className="flex items-center gap-3 mb-2">
              <item.icon size={20} className="text-brand-400" />
              <span className="font-semibold">{item.label}</span>
              <span className={`ml-auto text-sm font-medium ${item.color}`}>{item.status}</span>
            </div>
            <p className="text-gray-400 text-sm">{item.detail}</p>
          </div>
        ))}
      </div>

      {autonomous?.running && (
        <div className="card">
          <h3 className="text-lg font-semibold mb-2 flex items-center gap-2"><Bot size={18} /> Autonomous Log</h3>
          <div className="h-64 overflow-y-auto text-xs font-mono space-y-1 bg-dark-800 rounded-lg p-3">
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

      {research?.running && (
        <div className="card">
          <h3 className="text-lg font-semibold mb-2 flex items-center gap-2"><Search size={18} /> Research Progress</h3>
          <p className="text-sm text-gray-300">Topic: {research.topic || "-"}</p>
          <p className="text-sm text-gray-300">Step: {research.step || "-"}</p>
          <p className="text-sm text-gray-300">Progress: {research.progress || 0}%</p>
          <div className="h-2 bg-dark-700 rounded mt-2 overflow-hidden">
            <div className="h-full bg-brand-500 transition-all" style={{ width: `${research.progress || 0}%` }} />
          </div>
        </div>
      )}
    </div>
  );
}
