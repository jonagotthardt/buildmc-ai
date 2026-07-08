import { createContext, useContext, useEffect, useState, ReactNode } from "react";
import { api } from "./api";

interface AppStatus {
  status: any;
  system: any;
  logs: string[];
  training: any;
  crawl: any;
  research: any;
  autonomous: any;
  services: any;
  config: any;
  error: string | null;
  reachable: boolean;
  loading: { [key: string]: boolean };
  setLoading: (key: string, value: boolean) => void;
  startAction: (key: string, action: () => Promise<any>) => Promise<any>;
  refresh: () => void;
  loadConfig: () => Promise<void>;
  saveConfig: (data: any) => Promise<void>;
}

const AppStatusContext = createContext<AppStatus | undefined>(undefined);

export function AppStatusProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<any>(null);
  const [system, setSystem] = useState<any>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [training, setTraining] = useState<any>({});
  const [crawl, setCrawl] = useState<any>({});
  const [research, setResearch] = useState<any>({});
  const [autonomous, setAutonomous] = useState<any>({});
  const [services, setServices] = useState<any>({});
  const [config, setConfig] = useState<any>({});
  const [error, setError] = useState<string | null>(null);
  const [reachable, setReachable] = useState<boolean>(true);
  const [failures, setFailures] = useState<number>(0);
  const [loading, setLoadingState] = useState<{ [key: string]: boolean }>({});

  const setLoading = (key: string, value: boolean) => {
    setLoadingState((prev) => ({ ...prev, [key]: value }));
  };

  const startAction = async (key: string, action: () => Promise<any>) => {
    setLoading(key, true);
    setError(null);
    try {
      const res = await action();
      if (res?.error) {
        setError(res.error);
      }
      return res;
    } catch (e: any) {
      const msg = e?.message || String(e);
      setError(msg);
      throw e;
    } finally {
      setLoading(key, false);
      refresh();
    }
  };

  const loadConfig = async () => {
    try {
      const c = await api.getConfig();
      setConfig(c);
    } catch (e) {}
  };

  const saveConfig = async (data: any) => {
    try {
      await api.saveConfig(data);
      setConfig(data);
    } catch (e: any) {
      setError(e?.message || String(e));
    }
  };

  const refresh = async () => {
    await Promise.allSettled([
      api.getStatus().then((s) => {
        setStatus(s);
        setError(null);
        setFailures(0);
        setReachable(true);
      }).catch(() => {
        const next = failures + 1;
        setFailures(next);
        if (next >= 3) {
          setReachable(false);
          setStatus({ error: "API not reachable" });
        }
      }),
      api.getSystemStats().then(setSystem),
      api.getLogs(20).then(setLogs),
      api.getTrainingStatus().then(setTraining),
      api.getCrawlStatus().then(setCrawl),
      api.getResearchStatus().then(setResearch),
      api.getAutonomousStatus().then(setAutonomous),
      api.getServices().then(setServices),
      loadConfig(),
    ]);
  };

  const refreshTrainingLive = async () => {
    try {
      const live = await api.getTrainingLive();
      setTraining((prev: any) => ({ ...prev, ...live }));
      setError(null);
      setReachable(true);
    } catch {
      // API may not be up yet; full refresh handles reachability tracking.
    }
  };

  useEffect(() => {
    refresh();
    const fullInterval = setInterval(refresh, 5000);
    const liveInterval = setInterval(refreshTrainingLive, 1000);
    return () => {
      clearInterval(fullInterval);
      clearInterval(liveInterval);
    };
  }, []);

  return (
    <AppStatusContext.Provider
      value={{
        status,
        system,
        logs,
        training,
        crawl,
        research,
        autonomous,
        services,
        config,
        error,
        reachable,
        loading,
        setLoading,
        startAction,
        refresh,
        loadConfig,
        saveConfig,
      }}
    >
      {children}
    </AppStatusContext.Provider>
  );
}

export function useAppStatus() {
  const ctx = useContext(AppStatusContext);
  if (!ctx) throw new Error("useAppStatus must be used within AppStatusProvider");
  return ctx;
}
