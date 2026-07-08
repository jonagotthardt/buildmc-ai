import { useEffect, useState } from "react";
import { Play, Square, RefreshCw, Loader2, TrendingDown, Table2 } from "lucide-react";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip } from "recharts";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

const BASE_MODELS = [
  "HuggingFaceTB/SmolLM-360M",
  "HuggingFaceTB/SmolLM-1.7B",
  "microsoft/Phi-4-mini-instruct",
  "Qwen/Qwen2.5-0.5B",
  "Qwen/Qwen2.5-1.5B",
  "tinyllama/TinyLlama-1.1B-Chat",
];

export function Training() {
  const { training, config, error, loading, startAction, saveConfig } = useAppStatus();
  const [draft, setDraft] = useState<any>(config?.training || {});

  useEffect(() => {
    setDraft(config?.training || {});
  }, [config]);

  const startTraining = () =>
    startAction("training-start", () =>
      api.startTraining({
        base_model: draft.base_model,
        lora_rank: draft.lora_rank,
        lora_alpha: draft.lora_alpha,
        learning_rate: draft.learning_rate,
        max_seq_length: draft.max_seq_length,
        num_train_epochs: draft.num_train_epochs,
        per_device_batch_size: draft.per_device_batch_size,
        gradient_accumulation_steps: draft.gradient_accumulation_steps,
        use_gpu: draft.use_gpu,
      })
    );

  const stopTraining = () => startAction("training-stop", () => api.stopTraining());

  const updateDraft = (key: string, value: any) => {
    setDraft((prev: any) => ({ ...prev, [key]: value }));
  };

  const saveTrainingConfig = async () => {
    await saveConfig({ ...config, training: draft });
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Training</h2>
        <div className="flex gap-2">
          {training?.running ? (
            <button onClick={stopTraining} disabled={loading["training-stop"]} className="btn-danger flex items-center gap-2">
              {loading["training-stop"] ? <Loader2 size={16} className="animate-spin" /> : <Square size={16} />}
              Stop
            </button>
          ) : (
            <button onClick={startTraining} disabled={loading["training-start"]} className="btn-primary flex items-center gap-2">
              {loading["training-start"] ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
              {loading["training-start"] ? "Starting..." : "Start Training"}
            </button>
          )}
        </div>
      </div>

      {error && <div className="card bg-red-900/30 text-red-300 text-sm">{error}</div>}

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Aktueller Checkpoint</h3>
        <div className="space-y-4 text-sm">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-3">
            <div>
              <p className="text-xs text-gray-400">Checkpoint</p>
              <p className="font-mono text-gray-200">{training?.checkpoint?.current_checkpoint || "—"}</p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Status</p>
              <p className={training?.running ? "text-green-400" : "text-gray-400"}>
                {training?.running ? "Training läuft" : "Idle"}
              </p>
            </div>
          </div>

          <div>
            <p className="text-xs text-gray-400 mb-1">Fortschritt</p>
            <div className="flex items-center gap-3">
              <div className="w-full bg-gray-800 rounded-full h-3">
                <div
                  className="bg-brand-500 h-3 rounded-full transition-all"
                  style={{ width: `${Math.min(100, training?.checkpoint?.progress_percent || 0)}%` }}
                />
              </div>
              <span className="font-mono whitespace-nowrap">
                {training?.checkpoint?.progress_percent != null ? `${training.checkpoint.progress_percent.toFixed(1)} %` : "—"}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-3">
            <div>
              <p className="text-xs text-gray-400">Global Step</p>
              <p className="font-mono">
                {training?.checkpoint?.global_step != null
                  ? `${training.checkpoint.global_step} / ${training.checkpoint.max_steps || draft.max_steps || 500}`
                  : "—"}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Epoch</p>
              <p className="font-mono">
                {training?.checkpoint?.epoch != null
                  ? `${training.checkpoint.epoch.toFixed(2)} / ${training.checkpoint.total_epochs || draft.num_train_epochs || 1}`
                  : "—"}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Letzter Loss</p>
              <p className="font-mono">
                {training?.checkpoint?.current_loss != null ? training.checkpoint.current_loss.toFixed(4) : "—"}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Learning Rate</p>
              <p className="font-mono">
                {training?.checkpoint?.learning_rate != null ? training.checkpoint.learning_rate.toExponential(3) : "—"}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Letzter Save</p>
              <p className="font-mono">{training?.checkpoint?.last_save_text || "—"}</p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Hardware</p>
              <p className="font-mono">{training?.checkpoint?.backend || "—"}</p>
            </div>
            <div>
              <p className="text-xs text-gray-400">GPU</p>
              <p className="font-mono">{training?.checkpoint?.gpu || "—"}</p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Checkpoint-Größe</p>
              <p className="font-mono">
                {training?.checkpoint?.checkpoint_size_gb != null ? `${training.checkpoint.checkpoint_size_gb} GB` : "—"}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400">Resume möglich</p>
              <p className={training?.checkpoint?.resume_available ? "text-green-400" : "text-gray-400"}>
                {training?.checkpoint?.resume_available ? "Ja" : "Nein"}
              </p>
            </div>
          </div>

          {training?.checkpoint?.checkpoints && training.checkpoint.checkpoints.length > 1 && (
            <div className="mt-4">
              <p className="text-xs text-gray-400 mb-2">Letzte Checkpoints</p>
              <div className="flex flex-wrap gap-2">
                {training.checkpoint.checkpoints.slice(-10).map((cp: any) => (
                  <span key={cp.name} className="px-2 py-1 bg-gray-900 rounded text-xs font-mono">
                    {cp.name}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {training?.checkpoint?.checkpoints && training.checkpoint.checkpoints.length > 1 && (
        <div className="card">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <TrendingDown size={18} className="text-green-400" /> Training History
          </h3>
          <div className="h-64 mb-6">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={training.checkpoint.checkpoints.map((cp: any) => ({
                  step: cp.step,
                  loss: cp.loss ?? null,
                }))}
                margin={{ top: 5, right: 20, bottom: 20, left: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                <XAxis
                  dataKey="step"
                  type="number"
                  stroke="#9ca3af"
                  label={{ value: "Global Step", position: "insideBottom", offset: -10, fill: "#9ca3af" }}
                />
                <YAxis stroke="#9ca3af" domain={["auto", "auto"]} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#1f2937", border: "none", borderRadius: "0.375rem" }}
                  itemStyle={{ color: "#e5e7eb" }}
                  formatter={(value: any) => [value != null ? Number(value).toFixed(4) : "—", "Loss"]}
                  labelFormatter={(label: any) => `Step ${label}`}
                />
                <Line
                  type="monotone"
                  dataKey="loss"
                  stroke="#10b981"
                  strokeWidth={2}
                  dot={{ r: 4, fill: "#10b981" }}
                  activeDot={{ r: 6 }}
                  connectNulls
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <h4 className="text-sm font-semibold mb-3 flex items-center gap-2">
            <Table2 size={16} className="text-gray-400" /> Checkpoint-Vergleich
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs text-gray-400 uppercase bg-gray-900">
                <tr>
                  <th className="px-3 py-2 rounded-tl-lg">Checkpoint</th>
                  <th className="px-3 py-2">Step</th>
                  <th className="px-3 py-2">Epoch</th>
                  <th className="px-3 py-2 rounded-tr-lg">Loss</th>
                </tr>
              </thead>
              <tbody>
                {training.checkpoint.checkpoints.slice().reverse().map((cp: any) => (
                  <tr key={cp.name} className="border-b border-gray-800 last:border-b-0">
                    <td className="px-3 py-2 font-mono">{cp.name}</td>
                    <td className="px-3 py-2">{cp.step}</td>
                    <td className="px-3 py-2">{cp.epoch != null ? cp.epoch.toFixed(2) : "—"}</td>
                    <td className="px-3 py-2">{cp.loss != null ? cp.loss.toFixed(4) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <RefreshCw size={18} /> Hyperparameters
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <SelectField label="Base Model" value={draft.base_model} options={BASE_MODELS} onChange={(v) => updateDraft("base_model", v)} />
          <Field label="LoRA Rank" type="number" value={draft.lora_rank} onChange={(v) => updateDraft("lora_rank", Number(v))} />
          <Field label="LoRA Alpha" type="number" value={draft.lora_alpha} onChange={(v) => updateDraft("lora_alpha", Number(v))} />
          <Field label="Learning Rate" value={draft.learning_rate} onChange={(v) => updateDraft("learning_rate", Number(v))} />
          <Field label="Max Seq Length" type="number" value={draft.max_seq_length} onChange={(v) => updateDraft("max_seq_length", Number(v))} />
          <Field label="Epochs" type="number" value={draft.num_train_epochs} onChange={(v) => updateDraft("num_train_epochs", Number(v))} />
          <Field label="Max Steps" type="number" value={draft.max_steps} onChange={(v) => updateDraft("max_steps", Number(v))} />
          <Field label="Chunk Size" type="number" value={draft.chunk_size} onChange={(v) => updateDraft("chunk_size", Number(v))} />
          <Field label="Batch Size" type="number" value={draft.per_device_batch_size} onChange={(v) => updateDraft("per_device_batch_size", Number(v))} />
          <Field label="Grad Accum Steps" type="number" value={draft.gradient_accumulation_steps} onChange={(v) => updateDraft("gradient_accumulation_steps", Number(v))} />
          <div className="flex items-end gap-2 pb-2">
            <input
              type="checkbox"
              id="use_gpu"
              checked={draft.use_gpu !== false}
              onChange={(e) => updateDraft("use_gpu", e.target.checked)}
              className="w-4 h-4"
            />
            <label htmlFor="use_gpu" className="text-sm">Use GPU (DirectML)</label>
          </div>
        </div>
        <div className="flex gap-2 mt-4">
          <button onClick={saveTrainingConfig} className="btn-secondary">Save Parameters</button>
          <button
            onClick={() => {
              if (confirm("Reset Training Progress? This deletes the saved dataset progress. Already trained model weights are kept.")) {
                startAction("training-reset", () => api.resetTrainingProgress());
              }
            }}
            className="btn-danger"
          >
            Reset Training Progress
          </button>
        </div>
      </div>

      {training?.running && (
        <div className="card bg-blue-900/20 text-blue-200 text-sm">
          <p>
            Training läuft in einem eigenen PowerShell-Fenster. Dort siehst du alle Live-Logs und Fortschritte in Echtzeit.
          </p>
        </div>
      )}
    </div>
  );
}

function Field({ label, value, onChange, type = "text" }: { label: string; value: any; onChange: (v: string) => void; type?: string }) {
  return (
    <div>
      <label className="block text-sm text-gray-400 mb-1">{label}</label>
      <input
        type={type}
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        className="input w-full"
      />
    </div>
  );
}

function SelectField({ label, value, options, onChange }: { label: string; value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <div>
      <label className="block text-sm text-gray-400 mb-1">{label}</label>
      <select
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        className="input w-full"
      >
        {options.map((opt) => (
          <option key={opt} value={opt}>{opt}</option>
        ))}
      </select>
    </div>
  );
}
