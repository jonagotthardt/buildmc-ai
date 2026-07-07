import { useEffect, useState } from "react";
import { Play, Square, Cpu, Zap, RefreshCw, Loader2, ScrollText } from "lucide-react";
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

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="card lg:col-span-2">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Zap size={18} className="text-yellow-400" /> Status
          </h3>
          <div className="space-y-2 text-sm">
            <p>State: <span className={training?.running ? "text-green-400" : "text-gray-400"}>{training?.running ? "Running" : "Idle"}</span></p>
            <p>Epoch: {training?.epoch || 0} / {draft.num_train_epochs || 3}</p>
            <p>Step: {training?.step || 0}</p>
            <p>Loss: {training?.loss ? training.loss.toFixed(4) : "—"}</p>
            <p>ETA: {training?.eta || "—"}</p>
          </div>
        </div>

        <div className="card">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Cpu size={18} className="text-brand-400" /> Device
          </h3>
          <div className="flex items-center gap-2 mb-4">
            <input
              type="checkbox"
              id="use_gpu"
              checked={draft.use_gpu !== false}
              onChange={(e) => updateDraft("use_gpu", e.target.checked)}
              className="w-4 h-4"
            />
            <label htmlFor="use_gpu">Use GPU (DirectML)</label>
          </div>
          <p className="text-xs text-gray-400">
            If available, training runs on your AMD GPU via DirectML. Otherwise it falls back to CPU.
          </p>
        </div>
      </div>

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
          <Field label="Batch Size" type="number" value={draft.per_device_batch_size} onChange={(v) => updateDraft("per_device_batch_size", Number(v))} />
          <Field label="Grad Accum Steps" type="number" value={draft.gradient_accumulation_steps} onChange={(v) => updateDraft("gradient_accumulation_steps", Number(v))} />
        </div>
        <button onClick={saveTrainingConfig} className="btn-secondary mt-4">Save Parameters</button>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <ScrollText size={18} className="text-brand-400" /> Training Logs
        </h3>
        <div className="bg-gray-950 rounded-lg p-4 max-h-96 overflow-y-auto font-mono text-xs space-y-1">
          {training?.logs && training.logs.length > 0 ? (
            training.logs.map((line: string, i: number) => (
              <div key={i} className={line.startsWith("[ERROR]") ? "text-red-400" : "text-gray-300"}>{line}</div>
            ))
          ) : (
            <p className="text-gray-500">No training logs yet. Start training to see live output.</p>
          )}
        </div>
      </div>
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
