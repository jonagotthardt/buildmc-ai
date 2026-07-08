import { useEffect, useState, useRef } from "react";
import { Save, Power, PowerOff, Loader2, Zap, Gauge, Turtle, Rabbit, Rocket } from "lucide-react";
import { api } from "../lib/api";
import { useAppStatus } from "../lib/AppStatusContext";

const PERFORMANCE_PROFILES = {
  eco: { icon: Turtle, label: "Eco", interval_minutes: 10, topics_per_cycle: 1 },
  balanced: { icon: Gauge, label: "Balanced", interval_minutes: 5, topics_per_cycle: 3 },
  turbo: { icon: Rabbit, label: "Turbo", interval_minutes: 1, topics_per_cycle: 5 },
  super: { icon: Rocket, label: "Super", interval_minutes: 0.5, topics_per_cycle: 8 },
};

const BASE_MODELS = [
  "HuggingFaceTB/SmolLM-360M",
  "HuggingFaceTB/SmolLM-1.7B",
  "microsoft/Phi-4-mini-instruct",
  "Qwen/Qwen2.5-0.5B",
  "Qwen/Qwen2.5-1.5B",
  "tinyllama/TinyLlama-1.1B-Chat",
];

export function Settings() {
  const { services, config, error, loading, startAction, saveConfig } = useAppStatus();
  const [draft, setDraft] = useState<any>(config || {});
  const [saved, setSaved] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [hasChanges, setHasChanges] = useState(false);
  const saveTimeout = useRef<any>(null);

  useEffect(() => {
    setDraft(config || {});
    setHasChanges(false);
  }, [config]);

  const save = async (draftToSave: any = draft) => {
    try {
      await saveConfig(draftToSave);
      setSaved(true);
      setHasChanges(false);
      setLocalError(null);
      setTimeout(() => setSaved(false), 2000);
    } catch (e: any) {
      setLocalError(`Could not save config: ${e.message || e}`);
    }
  };

  const autoSave = (nextDraft: any) => {
    setHasChanges(true);
    if (saveTimeout.current) clearTimeout(saveTimeout.current);
    saveTimeout.current = setTimeout(() => save(nextDraft), 500);
  };

  const update = (section: string, key: string, value: any) => {
    setDraft((prev: any) => {
      const next = {
        ...prev,
        [section]: { ...prev[section], [key]: value },
      };
      autoSave(next);
      return next;
    });
  };

  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      if (hasChanges) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [hasChanges]);

  const handleManualSave = () => save(draft);

  const applyProfile = (key: keyof typeof PERFORMANCE_PROFILES) => {
    const p = PERFORMANCE_PROFILES[key];
    setDraft((prev: any) => {
      const next = {
        ...prev,
        autonomous: { ...(prev.autonomous || {}), interval_minutes: p.interval_minutes, topics_per_cycle: p.topics_per_cycle },
      };
      autoSave(next);
      return next;
    });
  };

  const toggleService = (name: string, action: "start" | "stop") => {
    const key = `settings-service-${name}-${action}`;
    startAction(key, () => api.controlService(name, action));
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Settings</h2>
        <button onClick={handleManualSave} className="btn-primary flex items-center gap-2">
          <Save size={16} /> {saved ? "Saved!" : hasChanges ? "Save Changes" : "Save Config"}
        </button>
      </div>

      {(error || localError) && <div className="card bg-red-900/30 text-red-300 text-sm">{error || localError}</div>}

      <div className="card">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2"><Zap size={18} /> Performance Profile</h3>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          {(Object.keys(PERFORMANCE_PROFILES) as Array<keyof typeof PERFORMANCE_PROFILES>).map((key) => {
            const p = PERFORMANCE_PROFILES[key];
            const Icon = p.icon;
            return (
              <button
                key={key}
                onClick={() => applyProfile(key)}
                className="card hover:bg-dark-700 transition-colors text-left"
              >
                <div className="flex items-center gap-2 mb-2">
                  <Icon size={18} className="text-brand-400" />
                  <span className="font-semibold">{p.label}</span>
                </div>
                <p className="text-xs text-gray-400">Interval: {p.interval_minutes < 1 ? `${p.interval_minutes * 60}s` : `${p.interval_minutes}m`}</p>
                <p className="text-xs text-gray-400">Topics: {p.topics_per_cycle}</p>
              </button>
            );
          })}
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Research & Knowledge Base</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <SettingField label="Research Interval (hours)" type="number" step="1" value={draft.research?.interval_hours} onChange={(v) => update("research", "interval_hours", Number(v))} />
          <SettingField label="KB Chunk Size" type="number" step="1" value={draft.knowledge_base?.chunk_size} onChange={(v) => update("knowledge_base", "chunk_size", Number(v))} />
          <SettingField label="KB Chunk Overlap" type="number" step="1" value={draft.knowledge_base?.chunk_overlap} onChange={(v) => update("knowledge_base", "chunk_overlap", Number(v))} />
          <SettingField label="KB Vector DB Path" value={draft.knowledge_base?.vector_db_path} onChange={(v) => update("knowledge_base", "vector_db_path", v)} />
          <SettingField label="KB Documents Path" value={draft.knowledge_base?.documents_path} onChange={(v) => update("knowledge_base", "documents_path", v)} />
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Autonomous Mode</h3>
        <p className="text-xs text-gray-400 mb-3">Collects data (crawl, ingest, research, dataset) for N cycles, then trains once. Repeats automatically.</p>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div>
            <label className="block text-sm text-gray-400 mb-1">Enabled</label>
            <input
              type="checkbox"
              checked={draft.autonomous?.enabled !== false}
              onChange={(e) => update("autonomous", "enabled", e.target.checked)}
              className="w-4 h-4"
            />
          </div>
          <SettingField label="Cycle Interval (minutes)" type="number" step="0.5" value={draft.autonomous?.interval_minutes} onChange={(v) => update("autonomous", "interval_minutes", Number(v))} />
          <SettingField label="Topics per Cycle" type="number" step="1" value={draft.autonomous?.topics_per_cycle} onChange={(v) => update("autonomous", "topics_per_cycle", Number(v))} />
          <SettingField label="Train every N Cycles" type="number" step="1" value={draft.autonomous?.train_every_n_cycles} onChange={(v) => update("autonomous", "train_every_n_cycles", Number(v))} />
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Training</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <div>
            <label className="block text-sm text-gray-400 mb-1">Training Enabled</label>
            <input
              type="checkbox"
              checked={draft.training?.enabled !== false}
              onChange={(e) => update("training", "enabled", e.target.checked)}
              className="w-4 h-4"
            />
          </div>
          <div>
            <label className="block text-sm text-gray-400 mb-1">Require GPU</label>
            <input
              type="checkbox"
              checked={draft.training?.require_gpu !== false}
              onChange={(e) => update("training", "require_gpu", e.target.checked)}
              className="w-4 h-4"
            />
          </div>
          <SettingField label="Min New Examples" type="number" step="1" value={draft.training?.min_new_examples} onChange={(v) => update("training", "min_new_examples", Number(v))} />
          <SettingField label="Training Interval (hours)" type="number" step="1" value={draft.training?.interval_hours} onChange={(v) => update("training", "interval_hours", Number(v))} />
          <SettingSelect label="Base Model" value={draft.training?.base_model} options={BASE_MODELS} onChange={(v) => update("training", "base_model", v)} />
          <SettingField label="Epochs" type="number" step="1" value={draft.training?.num_train_epochs} onChange={(v) => update("training", "num_train_epochs", Number(v))} />
          <SettingField label="Max Steps" type="number" step="1" value={draft.training?.max_steps} onChange={(v) => update("training", "max_steps", Number(v))} />
          <SettingField label="Chunk Size" type="number" step="1" value={draft.training?.chunk_size} onChange={(v) => update("training", "chunk_size", Number(v))} />
          <SettingField label="LoRA Rank" type="number" step="1" value={draft.training?.lora_rank} onChange={(v) => update("training", "lora_rank", Number(v))} />
          <SettingField label="LoRA Alpha" type="number" step="1" value={draft.training?.lora_alpha} onChange={(v) => update("training", "lora_alpha", Number(v))} />
          <SettingField label="Learning Rate" type="number" step="0.0001" value={draft.training?.learning_rate} onChange={(v) => update("training", "learning_rate", Number(v))} />
          <SettingField label="Max Seq Length" type="number" step="1" value={draft.training?.max_seq_length} onChange={(v) => update("training", "max_seq_length", Number(v))} />
          <SettingField label="Batch Size" type="number" step="1" value={draft.training?.per_device_batch_size} onChange={(v) => update("training", "per_device_batch_size", Number(v))} />
          <SettingField label="Grad Accum Steps" type="number" step="1" value={draft.training?.gradient_accumulation_steps} onChange={(v) => update("training", "gradient_accumulation_steps", Number(v))} />
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Resource Limits</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <SettingField label="Max CPU %" type="number" step="1" value={draft.resources?.max_cpu_percent} onChange={(v) => update("resources", "max_cpu_percent", Number(v))} />
          <SettingField label="Max RAM (GB)" type="number" step="0.5" value={draft.resources?.max_ram_gb} onChange={(v) => update("resources", "max_ram_gb", Number(v))} />
          <SettingField label="PyTorch Threads" type="number" step="1" value={draft.resources?.torch_threads} onChange={(v) => update("resources", "torch_threads", Number(v))} />
          <SettingField label="Process Priority" value={draft.resources?.process_priority} onChange={(v) => update("resources", "process_priority", v)} />
          <SettingField label="Model Output Dir" value={draft.training?.model_output_dir} onChange={(v) => update("training", "model_output_dir", v)} />
        </div>
        <p className="text-xs text-gray-400 mt-2">
          PyTorch threads controls training parallelism. Set to 0 to let PyTorch decide. Changes need a restart.
        </p>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold mb-4">Services</h3>
        <div className="space-y-2">
          {Object.entries(services).map(([name, info]: [string, any]) => {
            const startKey = `settings-service-${name}-start`;
            const stopKey = `settings-service-${name}-stop`;
            const isLoading = loading[startKey] || loading[stopKey];
            return (
              <div key={name} className="flex items-center justify-between bg-dark-700 rounded-lg p-3">
                <div>
                  <p className="font-medium text-sm">{name}</p>
                  <p className="text-xs text-gray-400">{info.active ? "Running" : "Stopped"}</p>
                </div>
                <button
                  onClick={() => toggleService(name, info.active ? "stop" : "start")}
                  disabled={isLoading}
                  className={`btn-secondary flex items-center gap-2 text-sm ${info.active ? "text-red-400" : "text-green-400"}`}
                >
                  {isLoading ? <Loader2 size={14} className="animate-spin" /> : info.active ? <PowerOff size={14} /> : <Power size={14} />}
                  {info.active ? "Stop" : "Start"}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function SettingField({ label, value, onChange, type = "text", step }: { label: string; value: any; onChange: (v: string) => void; type?: string; step?: string }) {
  return (
    <div>
      <label className="block text-sm text-gray-400 mb-1">{label}</label>
      <input type={type} step={step} value={value ?? ""} onChange={(e) => onChange(e.target.value)} className="input w-full" />
    </div>
  );
}

function SettingSelect({ label, value, options, onChange }: { label: string; value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <div>
      <label className="block text-sm text-gray-400 mb-1">{label}</label>
      <select value={value ?? ""} onChange={(e) => onChange(e.target.value)} className="input w-full">
        {options.map((opt) => (
          <option key={opt} value={opt}>{opt}</option>
        ))}
      </select>
    </div>
  );
}
