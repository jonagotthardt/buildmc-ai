import { invoke } from "@tauri-apps/api/core";

// Helper: try Tauri command first, fall back to HTTP API if running outside Tauri
async function invokeOrFetch<T>(command: string, args: any, endpoint: string, options?: RequestInit): Promise<T> {
  const isTauri = typeof window !== "undefined" && (window as any).__TAURI__;
  if (isTauri) {
    try {
      return await invoke(command, args);
    } catch (e: any) {
      console.warn(`Tauri command ${command} failed:`, e);
    }
  }
  const res = await fetch(`http://localhost:8787${endpoint}`, options);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export const api = {
  getStatus: () => invokeOrFetch<any>("get_status", {}, "/status"),
  getSystemStats: () => invokeOrFetch<any>("get_system_stats", {}, "/system/stats"),
  getLogs: (lines: number) => invokeOrFetch<string[]>("get_logs", { lines }, `/logs?lines=${lines}`),
  getConfig: () => invokeOrFetch<any>("load_config", {}, "/config"),
  saveConfig: (config: any) => invokeOrFetch<any>("save_config", { config }, "/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  }),
  startTraining: (params: any) => invokeOrFetch<any>("start_training", params, "/training/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  }),
  stopTraining: () => invokeOrFetch<any>("stop_training", {}, "/training/stop", { method: "POST" }),
  resetTrainingProgress: () => invokeOrFetch<any>("reset_training_progress", {}, "/training/reset", { method: "POST" }),
  getTrainingStatus: () => invokeOrFetch<any>("get_training_status", {}, "/training/status"),
  getTrainingLive: () => invokeOrFetch<any>("get_training_live", {}, "/training/live"),
  startCrawl: () => invokeOrFetch<any>("start_crawl", {}, "/crawl/start", { method: "POST" }),
  stopCrawl: () => invokeOrFetch<any>("stop_crawl", {}, "/crawl/stop", { method: "POST" }),
  getCrawlStatus: () => invokeOrFetch<any>("get_crawl_status", {}, "/crawl/status"),
  searchKb: (query: string) => invokeOrFetch<any>("search_kb", { query }, `/kb/search?query=${encodeURIComponent(query)}`),
  browseKb: (limit: number = 50, offset: number = 0) => invokeOrFetch<any>("browse_kb", { limit, offset }, `/kb/browse?limit=${limit}&offset=${offset}`),
  getKbStats: () => invokeOrFetch<any>("get_kb_stats", {}, "/kb/stats"),
  startResearch: (topic: string, depth: number) => invokeOrFetch<any>("start_research", { topic, depth }, "/research/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, depth }),
  }),
  getResearchStatus: () => invokeOrFetch<any>("get_research_status", {}, "/research/status"),
  resetResearch: () => invokeOrFetch<any>("reset_research", {}, "/research/reset", { method: "POST" }),
  getResearchPlan: () => invokeOrFetch<any>("get_research_plan", {}, "/research/plan"),
  getResearchCatalog: () => invokeOrFetch<any>("get_research_catalog", {}, "/research/catalog"),
  startAutonomous: () => invokeOrFetch<any>("start_autonomous", {}, "/autonomous/start", { method: "POST" }),
  stopAutonomous: () => invokeOrFetch<any>("stop_autonomous", {}, "/autonomous/stop", { method: "POST" }),
  getAutonomousStatus: () => invokeOrFetch<any>("get_autonomous_status", {}, "/autonomous/status"),
  chat: (messages: any[]) => invokeOrFetch<any>("chat", { messages }, "/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages }),
  }),
  deployModel: (path: string) => invokeOrFetch<any>("deploy_model", { path }, "/models/deploy", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  }),
  getModels: () => invokeOrFetch<any>("get_models", {}, "/models"),
  saveFeedback: (entry: any) => invokeOrFetch<any>("save_feedback", { entry }, "/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entry }),
  }),
  controlService: (name: string, action: "start" | "stop" | "enable" | "disable") =>
    invokeOrFetch<any>("control_service", { name, action }, `/services/${name}/${action}`, { method: "POST" }),
  getServices: () => invokeOrFetch<any>("get_services", {}, "/services"),
  startLocalApiServer: () => invoke("start_local_api_server", {}),
  startLocalScheduler: () => invoke("start_local_scheduler", {}),
  startLocalTraining: () => invoke("start_local_training", {}),
};

export function listenToEvents<T>(_event: string, _handler: (payload: T) => void) {
  // Tauri events: implemented via invoke once available
  // HTTP fallback: long polling handled per component
  return { unsubscribe: () => {} };
}
