import { useEffect, useState } from "react";
import { Check, Upload, Loader2 } from "lucide-react";
import { api } from "../lib/api";

export function Models() {
  const [models, setModels] = useState<any[]>([]);
  const [status, setStatus] = useState<any>({});
  const [loadingPath, setLoadingPath] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    load();
  }, []);

  const load = async () => {
    try {
      const [m, s] = await Promise.all([api.getModels(), api.getStatus()]);
      setModels(m?.models || []);
      setStatus(s);
      setError(null);
    } catch (e: any) {
      setError(e.message || "Could not load models");
    }
  };

  const deploy = async (path: string) => {
    setLoadingPath(path);
    setError(null);
    try {
      await api.deployModel(path);
      await load();
    } catch (e: any) {
      setError(e.message || "Deploy failed");
    } finally {
      setLoadingPath(null);
    }
  };

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-bold">Models</h2>

      {error && <div className="card bg-red-900/30 text-red-300 text-sm">{error}</div>}

      <div className="card">
        <h3 className="text-lg font-semibold mb-2">Current Best Model</h3>
        <p className="text-sm text-gray-400">{status.model || "No model deployed yet"}</p>
        <p className="text-sm text-gray-400 mt-1">Ready: {status.ready ? "Yes" : "No"}</p>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <Upload size={18} /> Available Models
        </h3>
        <div className="space-y-2">
          {models.map((m, i) => (
            <div key={i} className="flex items-center justify-between bg-dark-700 rounded-lg p-3">
              <div>
                <p className="font-medium text-sm">{m.name}</p>
                <p className="text-xs text-gray-400">{m.path}</p>
              </div>
              <button
                onClick={() => deploy(m.path)}
                disabled={loadingPath === m.path}
                className="btn-secondary flex items-center gap-2 text-sm"
              >
                {loadingPath === m.path ? <Loader2 size={14} className="animate-spin" /> : <Check size={14} />}
                {loadingPath === m.path ? "Deploying..." : "Deploy"}
              </button>
            </div>
          ))}
          {models.length === 0 && <p className="text-gray-500 text-sm">No models found</p>}
        </div>
      </div>
    </div>
  );
}
