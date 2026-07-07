import { useEffect, useState } from "react";
import { ScrollText, RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

export function Logs() {
  const { logs } = useAppStatus();
  const [apiLogs, setApiLogs] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const res = await api.getLogs(100);
      setApiLogs(res || []);
    } catch (e) {
      setApiLogs([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold flex items-center gap-2"><ScrollText size={24} /> Logs</h2>
        <button onClick={load} disabled={loading} className="btn-secondary flex items-center gap-2">
          {loading ? <span className="animate-spin">⏳</span> : <RefreshCw size={16} />}
          Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card">
          <h3 className="text-lg font-semibold mb-3">Recent App Logs</h3>
          <div className="h-96 overflow-y-auto text-xs font-mono space-y-1 bg-dark-800 rounded-lg p-3">
            {logs.length === 0 ? <p className="text-gray-500">No logs yet</p> : logs.map((line, i) => <div key={i} className="text-gray-300">{line}</div>)}
          </div>
        </div>
        <div className="card">
          <h3 className="text-lg font-semibold mb-3">API / Server Logs</h3>
          <div className="h-96 overflow-y-auto text-xs font-mono space-y-1 bg-dark-800 rounded-lg p-3">
            {apiLogs.length === 0 ? <p className="text-gray-500">No API logs available</p> : apiLogs.map((line, i) => <div key={i} className="text-gray-300">{line}</div>)}
          </div>
        </div>
      </div>
    </div>
  );
}
