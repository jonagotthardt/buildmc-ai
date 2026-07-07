use reqwest::Client;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, ProcessRefreshKind, RefreshKind, System};
use tauri::command;
use tauri::Emitter;
use tauri::Manager;

const API_PORT: u32 = 8787;
const LOG_FILE: &str = "data/logs/scheduler.log";
const TRAINING_LOG_FILE: &str = "data/logs/training.jsonl";

#[derive(Default)]
struct ServiceState {
    pids: Mutex<HashMap<String, u32>>,
}

fn project_dir() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    // If running from installed .msi, resources are next to binary; source dir is buildmc-ai
    if exe_dir.join("buildmc_ai").exists() {
        return exe_dir;
    }
    // Try common Windows development paths
    if cfg!(target_os = "windows") {
        for env_var in ["USERPROFILE", "LOCALAPPDATA", "APPDATA"] {
            if let Ok(dir) = std::env::var(env_var) {
                let candidates = [
                    PathBuf::from(&dir).join("CascadeProjects").join("buildmc-ai"),
                    PathBuf::from(&dir).join("buildmc-ai"),
                ];
                for c in &candidates {
                    if c.join(".venv").exists() {
                        return c.clone();
                    }
                }
            }
        }
        // Hardcoded fallback for known installation on this machine
        let hardcoded = PathBuf::from(r"C:\Users\jonag\CascadeProjects\buildmc-ai");
        if hardcoded.join(".venv").exists() {
            return hardcoded;
        }
    }
    // Development fallback
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn api_url() -> String {
    format!("http://127.0.0.1:{}", API_PORT)
}

fn reqwest_client() -> Client {
    Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .unwrap_or_else(|_| Client::new())
}

#[command]
async fn get_status(state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    let mut status = reqwest_client()
        .get(format!("{}/status", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;

    // Enrich with counts
    let count_res = reqwest_client()
        .get(format!("{}/dataset/count", api_url()))
        .send()
        .await;
    if let Ok(count_resp) = count_res {
        if let Ok(count) = count_resp.json::<Value>().await {
            if let Some(n) = count.get("sft_examples").and_then(|v| v.as_u64()) {
                status["sft_examples"] = Value::from(n);
            }
        }
    }
    if let Ok(s) = get_kb_stats().await {
        status["kb_entries"] = s.get("chunks").cloned().unwrap_or(Value::Null);
    }
    status["scheduler"] = get_services(state).await.map(|s| {
        if s.get("buildmc-ai-scheduler").and_then(|v| v.get("active")).and_then(|v| v.as_bool()).unwrap_or(false) {
            "running"
        } else {
            "stopped"
        }
    }).unwrap_or("unknown").into();
    Ok(status)
}

#[command]
async fn get_system_stats() -> Result<Value, String> {
    let mut sys = System::new_with_specifics(
        RefreshKind::new()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    );
    sys.refresh_all();
    let cpu = sys.cpus().first().map(|c| c.cpu_usage()).unwrap_or(0.0);
    let total_mem = sys.total_memory() as f64 / 1024.0 / 1024.0 / 1024.0;
    let used_mem = sys.used_memory() as f64 / 1024.0 / 1024.0 / 1024.0;

    let gpu_info = get_gpu_info().await;

    Ok(serde_json::json!({
        "cpu_percent": cpu,
        "ram_total_gb": total_mem,
        "ram_used_gb": used_mem,
        "gpu_name": gpu_info.0,
        "vram_total_gb": gpu_info.1,
        "vram_used_gb": gpu_info.2,
    }))
}

async fn get_gpu_info() -> (String, f64, f64) {
    // On Windows, use WMI via PowerShell to get the primary GPU
    if cfg!(target_os = "windows") {
        return get_windows_gpu_info().await;
    }
    // Try rocm-smi on Linux
    if let Ok(output) = tokio::process::Command::new("rocm-smi")
        .args(["--showmeminfo", "VRAM", "--csv"])
        .output()
        .await
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            for line in text.lines().skip(1) {
                let parts: Vec<&str> = line.split(',').collect();
                if parts.len() >= 3 {
                    if let (Ok(total), Ok(used)) = (parts[1].trim().parse::<f64>(), parts[2].trim().parse::<f64>()) {
                        let name = get_gpu_name().await;
                        return (name, total / 1024.0 / 1024.0, used / 1024.0 / 1024.0);
                    }
                }
            }
        }
    }
    // Fallback via rocminfo to at least get the name
    (get_gpu_name().await, 0.0, 0.0)
}

async fn get_gpu_name() -> String {
    if cfg!(target_os = "windows") {
        return get_windows_gpu_name().await;
    }
    if let Ok(output) = tokio::process::Command::new("rocminfo").output().await {
        let text = String::from_utf8_lossy(&output.stdout);
        for line in text.lines() {
            if line.contains("Marketing Name:") && !line.contains("CPU") {
                return line.split("Marketing Name:").nth(1).unwrap_or("AMD GPU").trim().to_string();
            }
        }
    }
    "Unknown GPU".to_string()
}

async fn get_windows_gpu_name() -> String {
    if let Ok(output) = tokio::process::Command::new("powershell")
        .args(["-Command", "Get-CimInstance Win32_VideoController | Select-Object -First 1 Name | ConvertTo-Json -Compress"])
        .output()
        .await
    {
        let text = String::from_utf8_lossy(&output.stdout);
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            if let Some(name) = value.get("Name").and_then(|v| v.as_str()) {
                return name.to_string();
            }
        }
    }
    "Unknown GPU".to_string()
}

async fn get_windows_gpu_info() -> (String, f64, f64) {
    let name = get_windows_gpu_name().await;
    let total_gb = if let Ok(output) = tokio::process::Command::new("powershell")
        .args(["-Command", "(Get-CimInstance Win32_VideoController | Select-Object -First 1 AdapterRAM).AdapterRAM / 1GB | ConvertTo-Json -Compress"])
        .output()
        .await
    {
        let text = String::from_utf8_lossy(&output.stdout);
        text.trim().parse::<f64>().unwrap_or(0.0)
    } else {
        0.0
    };
    (name, total_gb, 0.0)
}

#[command]
async fn get_logs(lines: u32) -> Result<Vec<String>, String> {
    let path = project_dir().join(LOG_FILE);
    if !path.exists() {
        return Ok(vec![]);
    }
    let content = tokio::fs::read_to_string(&path).await.map_err(|e| e.to_string())?;
    let mut lines_vec: Vec<String> = content.lines().map(|s| s.to_string()).collect();
    let start = lines_vec.len().saturating_sub(lines as usize);
    Ok(lines_vec.split_off(start))
}

#[command]
async fn load_config() -> Result<Value, String> {
    let path = project_dir().join("config.yaml");
    if !path.exists() {
        return Ok(serde_json::json!({}));
    }
    let content = tokio::fs::read_to_string(&path).await.map_err(|e| e.to_string())?;
    let yaml: serde_yaml::Value = serde_yaml::from_str(&content).map_err(|e| e.to_string())?;
    let json = serde_yaml_to_json(&yaml);
    Ok(json)
}

#[command]
async fn save_config(config: Value) -> Result<Value, String> {
    let path = project_dir().join("config.yaml");
    let yaml_str = serde_yaml::to_string(&config).map_err(|e| e.to_string())?;
    tokio::fs::write(&path, yaml_str).await.map_err(|e| e.to_string())?;

    // Also POST to Python API so it invalidates its config cache
    let _ = reqwest_client()
        .post(format!("{}/config", api_url()))
        .header("Content-Type", "application/json")
        .body(config.to_string())
        .send()
        .await;

    Ok(config)
}

fn serde_yaml_to_json(yaml: &serde_yaml::Value) -> Value {
    match yaml {
        serde_yaml::Value::Null => Value::Null,
        serde_yaml::Value::Bool(b) => Value::Bool(*b),
        serde_yaml::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Number(i.into())
            } else if let Some(f) = n.as_f64() {
                Value::Number(serde_json::Number::from_f64(f).unwrap_or(0.into()))
            } else {
                Value::String(n.to_string())
            }
        }
        serde_yaml::Value::String(s) => Value::String(s.clone()),
        serde_yaml::Value::Sequence(arr) => Value::Array(arr.iter().map(serde_yaml_to_json).collect()),
        serde_yaml::Value::Mapping(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v) in map {
                let key = k.as_str().unwrap_or("").to_string();
                obj.insert(key, serde_yaml_to_json(v));
            }
            Value::Object(obj)
        }
        serde_yaml::Value::Tagged(t) => serde_yaml_to_json(&t.value),
    }
}

#[allow(dead_code)]
fn serde_json_to_yaml(value: &Value) -> Result<serde_yaml::Value, serde_yaml::Error> {
    let yaml_str = serde_yaml::to_string(value)?;
    serde_yaml::from_str(&yaml_str)
}

#[command]
async fn start_training(params: Value) -> Result<Value, String> {
    let client = reqwest_client();
    let res = client
        .post(format!("{}/training/start", api_url()))
        .json(&params)
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn stop_training() -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/training/stop", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_training_status() -> Result<Value, String> {
    let mut status = reqwest_client()
        .get(format!("{}/training/status", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;

    // Append last training log entry
    let path = project_dir().join(TRAINING_LOG_FILE);
    if let Ok(content) = tokio::fs::read_to_string(&path).await {
        if let Some(last) = content.lines().last() {
            if let Ok(entry) = serde_json::from_str::<Value>(last) {
                if let Some(epoch) = entry.get("epoch") {
                    status["epoch"] = epoch.clone();
                }
                if let Some(step) = entry.get("step") {
                    status["step"] = step.clone();
                }
                if let Some(loss) = entry.get("loss") {
                    status["loss"] = loss.clone();
                }
                if let Some(eta) = entry.get("eta") {
                    status["eta"] = eta.clone();
                }
            }
        }
    }
    Ok(status)
}

#[command]
async fn start_crawl() -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/crawl/start", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn stop_crawl() -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/crawl/stop", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_crawl_status() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/crawl/status", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn search_kb(query: String) -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/kb/search?query={}", api_url(), urlencoding::encode(&query)))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn browse_kb(limit: u32, offset: u32) -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/kb/browse?limit={}&offset={}", api_url(), limit, offset))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_kb_stats() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/kb/stats", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn start_research(topic: String, depth: u32) -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/research/start", api_url()))
        .json(&serde_json::json!({"topic": topic, "depth": depth}))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_research_status() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/research/status", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn reset_research() -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/research/reset", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_research_plan() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/research/plan", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn start_autonomous() -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/autonomous/start", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn stop_autonomous() -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/autonomous/stop", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_autonomous_status() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/autonomous/status", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_research_catalog() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/research/catalog", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn chat(messages: Vec<Value>) -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/chat", api_url()))
        .json(&serde_json::json!({"messages": messages}))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn save_feedback(entry: Value) -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/feedback", api_url()))
        .json(&serde_json::json!({"entry": entry}))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn deploy_model(path: String) -> Result<Value, String> {
    let res = reqwest_client()
        .post(format!("{}/models/deploy", api_url()))
        .json(&serde_json::json!({"path": path}))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn get_models() -> Result<Value, String> {
    let res = reqwest_client()
        .get(format!("{}/models", api_url()))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json::<Value>()
        .await
        .map_err(|e| e.to_string())?;
    Ok(res)
}

#[command]
async fn control_service(
    name: String,
    action: String,
    state: tauri::State<'_, ServiceState>,
) -> Result<Value, String> {
    if cfg!(target_os = "windows") {
        match action.as_str() {
            "start" => match name.as_str() {
                "buildmc-ai-api" => return start_local_api_server(state).await,
                "buildmc-ai-scheduler" => return start_local_scheduler(state).await,
                _ => return Err("unknown service".to_string()),
            },
            "stop" => return stop_local_service(name, state).await,
            _ => return Ok(serde_json::json!({"ok": false, "error": "unsupported action"})),
        }
    }
    let output = tokio::process::Command::new("systemctl")
        .args(["--user", &action, &name])
        .output()
        .await
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "ok": output.status.success(),
        "stdout": String::from_utf8_lossy(&output.stdout).to_string(),
        "stderr": String::from_utf8_lossy(&output.stderr).to_string(),
    }))
}

async fn _api_is_healthy() -> bool {
    match reqwest_client().get(format!("{}/status", api_url())).send().await {
        Ok(res) => res.status().is_success(),
        Err(_) => false,
    }
}

fn process_matches_service(p: &sysinfo::Process, name: &str) -> bool {
    let cmd = p
        .cmd()
        .iter()
        .map(|s| s.to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join(" ");
    match name {
        "buildmc-ai-api" => cmd.contains("buildmc_ai.api.server"),
        "buildmc-ai-scheduler" => cmd.contains("buildmc_ai.scheduler.main"),
        "buildmc-ai-training" => cmd.contains("train_directml.py"),
        _ => false,
    }
}

#[command]
async fn get_services(state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    let mut result = serde_json::Map::new();
    if cfg!(target_os = "windows") {
        let tracked_pids: std::collections::HashMap<String, u32> = {
            let pids = state.pids.lock().map_err(|e| e.to_string())?;
            ["buildmc-ai-scheduler", "buildmc-ai-api", "buildmc-ai-training"]
                .iter()
                .filter_map(|name| pids.get(*name).map(|pid| (name.to_string(), *pid)))
                .collect()
        };
        let mut sys = System::new_with_specifics(
            RefreshKind::new().with_processes(ProcessRefreshKind::everything()),
        );
        sys.refresh_all();
        let api_healthy = _api_is_healthy().await;
        for name in ["buildmc-ai-scheduler", "buildmc-ai-api", "buildmc-ai-training"] {
            let tracked_active = tracked_pids
                .get(name)
                .map(|pid| sys.process(sysinfo::Pid::from_u32(*pid)).is_some())
                .unwrap_or(false);
            let orphaned_active = sys.processes().values().any(|p| process_matches_service(p, name));
            let mut active = tracked_active || orphaned_active;
            if name == "buildmc-ai-api" {
                active = active && api_healthy;
            }
            let mut obj = serde_json::Map::new();
            obj.insert("active".to_string(), Value::Bool(active));
            obj.insert("enabled".to_string(), Value::Bool(true));
            result.insert(name.to_string(), Value::Object(obj));
        }
    } else {
        for name in ["buildmc-ai-scheduler", "buildmc-ai-api"] {
            let active = tokio::process::Command::new("systemctl")
                .args(["--user", "is-active", name])
                .output()
                .await
                .map(|o| o.status.success())
                .unwrap_or(false);
            let enabled = tokio::process::Command::new("systemctl")
                .args(["--user", "is-enabled", name])
                .output()
                .await
                .map(|o| o.status.success())
                .unwrap_or(false);
            let mut obj = serde_json::Map::new();
            obj.insert("active".to_string(), Value::Bool(active));
            obj.insert("enabled".to_string(), Value::Bool(enabled));
            result.insert(name.to_string(), Value::Object(obj));
        }
    }
    Ok(Value::Object(result))
}

#[command]
async fn start_local_api_server(state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    let dir = project_dir();
    let name = "buildmc-ai-api";
    {
        let pids = state.pids.lock().map_err(|e| e.to_string())?;
        if let Some(&pid) = pids.get(name) {
            let mut sys = System::new_with_specifics(RefreshKind::new().with_processes(ProcessRefreshKind::everything()));
            sys.refresh_all();
            if sys.process(sysinfo::Pid::from_u32(pid)).is_some() {
                return Ok(serde_json::json!({"ok": true, "pid": pid, "note": "API server already running"}));
            }
        }
    }
    if cfg!(target_os = "windows") {
        let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
        let python = std::fs::canonicalize(dir.join(".venv").join("Scripts").join("python.exe")).unwrap_or_else(|_| dir.join(".venv").join("Scripts").join("python.exe"));
        let output = tokio::process::Command::new(&python)
            .args(["-m", "buildmc_ai.api.server"])
            .current_dir(&dir)
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn API server: {} (python={}, dir={})", e, python.display(), dir.display()))?;
        let pid = output.id().unwrap_or(0);
        {
            let mut pids = state.pids.lock().map_err(|e| e.to_string())?;
            pids.insert("buildmc-ai-api".to_string(), pid);
        }
        // Wait up to 5 seconds for the API to respond
        let mut healthy = false;
        for _ in 0..25 {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            if _api_is_healthy().await {
                healthy = true;
                break;
            }
        }
        if healthy {
            Ok(serde_json::json!({"ok": true, "pid": pid}))
        } else {
            Err(format!("API server process started but did not respond on {}/status", api_url()))
        }
    } else {
        let script = dir.join("run_api_server.sh");
        if !script.exists() {
            return Err("run_api_server.sh not found".to_string());
        }
        let output = tokio::process::Command::new("bash")
            .arg(&script)
            .current_dir(&dir)
            .spawn()
            .map_err(|e| e.to_string())?;
        let pid = output.id().unwrap_or(0);
        state.pids.lock().map_err(|e| e.to_string())?.insert("buildmc-ai-api".to_string(), pid);
        Ok(serde_json::json!({"pid": pid}))
    }
}

#[command]
async fn start_local_scheduler(state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    let dir = project_dir();
    let name = "buildmc-ai-scheduler";
    {
        let pids = state.pids.lock().map_err(|e| e.to_string())?;
        if let Some(&pid) = pids.get(name) {
            let mut sys = System::new_with_specifics(RefreshKind::new().with_processes(ProcessRefreshKind::everything()));
            sys.refresh_all();
            if sys.process(sysinfo::Pid::from_u32(pid)).is_some() {
                return Ok(serde_json::json!({"ok": true, "pid": pid, "note": "Scheduler already running"}));
            }
        }
    }
    if cfg!(target_os = "windows") {
        let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
        let python = std::fs::canonicalize(dir.join(".venv").join("Scripts").join("python.exe")).unwrap_or_else(|_| dir.join(".venv").join("Scripts").join("python.exe"));
        let output = tokio::process::Command::new(&python)
            .args(["-m", "buildmc_ai.scheduler.main"])
            .current_dir(&dir)
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn scheduler: {} (python={}, dir={})", e, python.display(), dir.display()))?;
        let pid = output.id().unwrap_or(0);
        {
            let mut pids = state.pids.lock().map_err(|e| e.to_string())?;
            pids.insert("buildmc-ai-scheduler".to_string(), pid);
        }
        // Give the scheduler a moment to start; verify it is still alive
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        let mut sys = System::new_with_specifics(RefreshKind::new().with_processes(ProcessRefreshKind::everything()));
        sys.refresh_all();
        if sys.process(sysinfo::Pid::from_u32(pid)).is_some() {
            Ok(serde_json::json!({"ok": true, "pid": pid}))
        } else {
            Err("Scheduler process started but exited immediately".to_string())
        }
    } else {
        let script = dir.join("run_scheduler.sh");
        if !script.exists() {
            return Err("run_scheduler.sh not found".to_string());
        }
        let output = tokio::process::Command::new("bash")
            .arg(&script)
            .current_dir(&dir)
            .spawn()
            .map_err(|e| e.to_string())?;
        let pid = output.id().unwrap_or(0);
        state.pids.lock().map_err(|e| e.to_string())?.insert("buildmc-ai-scheduler".to_string(), pid);
        Ok(serde_json::json!({"pid": pid}))
    }
}

#[command]
async fn start_local_training(state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    let dir = project_dir();
    if cfg!(target_os = "windows") {
        let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
        let python = std::fs::canonicalize(dir.join(".venv").join("Scripts").join("python.exe")).unwrap_or_else(|_| dir.join(".venv").join("Scripts").join("python.exe"));
        let output = tokio::process::Command::new(&python)
            .args(["train_directml.py"])
            .current_dir(&dir)
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn training: {} (python={}, dir={})", e, python.display(), dir.display()))?;
        let pid = output.id().unwrap_or(0);
        state.pids.lock().map_err(|e| e.to_string())?.insert("buildmc-ai-training".to_string(), pid);
        Ok(serde_json::json!({"pid": pid}))
    } else {
        let script = dir.join("train_linux.sh");
        if !script.exists() {
            return Err("train_linux.sh not found".to_string());
        }
        let output = tokio::process::Command::new("bash")
            .arg(&script)
            .current_dir(&dir)
            .spawn()
            .map_err(|e| e.to_string())?;
        let pid = output.id().unwrap_or(0);
        state.pids.lock().map_err(|e| e.to_string())?.insert("buildmc-ai-training".to_string(), pid);
        Ok(serde_json::json!({"pid": pid}))
    }
}

#[command]
async fn stop_local_service(name: String, state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    let pid = {
        let mut pids = state.pids.lock().map_err(|e| e.to_string())?;
        pids.remove(&name)
    };
    let ok = if let Some(pid) = pid {
        tokio::process::Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .output()
            .await
            .map(|o| o.status.success())
            .unwrap_or(false)
    } else {
        false
    };
    Ok(serde_json::json!({"ok": ok, "name": name}))
}

#[command]
async fn ensure_services(state: tauri::State<'_, ServiceState>) -> Result<Value, String> {
    // If systemd services are not active, start the local scripts as fallback
    let services = get_services(state.clone()).await?;
    let mut started = vec![];
    if !services
        .get("buildmc-ai-api")
        .and_then(|v| v.get("active"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        start_local_api_server(state.clone()).await?;
        started.push("api");
    }
    if !services
        .get("buildmc-ai-scheduler")
        .and_then(|v| v.get("active"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        start_local_scheduler(state).await?;
        started.push("scheduler");
    }
    Ok(serde_json::json!({ "started": started }))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_log::Builder::default().build())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_http::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![
            get_status,
            get_system_stats,
            get_logs,
            load_config,
            save_config,
            start_training,
            stop_training,
            get_training_status,
            start_crawl,
            stop_crawl,
            get_crawl_status,
            search_kb,
            browse_kb,
            get_kb_stats,
            start_research,
            get_research_status,
            reset_research,
            get_research_plan,
            start_autonomous,
            stop_autonomous,
            get_autonomous_status,
            get_research_catalog,
            chat,
            save_feedback,
            deploy_model,
            get_models,
            control_service,
            get_services,
            ensure_services,
            start_local_api_server,
            start_local_scheduler,
            start_local_training,
        ])
        .manage(ServiceState::default())
        .setup(|_app| {
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                let handle = window.app_handle().clone();
                tauri::async_runtime::spawn(async move {
                    let _ = stop_all_tracked_services(&handle).await;
                });
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

async fn stop_all_tracked_services(handle: &tauri::AppHandle) -> Result<(), String> {
    let state: tauri::State<'_, ServiceState> = handle.state();
    let pids: HashMap<String, u32> = {
        let mut pids = state.pids.lock().map_err(|e| e.to_string())?;
        std::mem::take(&mut *pids)
    };
    for (_, pid) in pids {
        let _ = tokio::process::Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .output()
            .await;
    }
    // Also kill orphaned processes by name
    let mut sys = System::new_with_specifics(RefreshKind::new().with_processes(ProcessRefreshKind::everything()));
    sys.refresh_all();
    for name in ["buildmc-ai-api", "buildmc-ai-scheduler", "buildmc-ai-training"] {
        for proc in sys.processes().values() {
            if process_matches_service(proc, name) {
                let _ = tokio::process::Command::new("taskkill")
                    .args(["/F", "/PID", &proc.pid().as_u32().to_string()])
                    .output()
                    .await;
            }
        }
    }
    Ok(())
}

async fn ensure_services_internal(handle: &tauri::AppHandle) -> Result<(), String> {
    let state: tauri::State<'_, ServiceState> = handle.state();
    let mut started = vec![];
    let mut errors = vec![];

    for attempt in 1..=3 {
        let services = get_services(state.clone()).await?;
        let api_active = services
            .get("buildmc-ai-api")
            .and_then(|v| v.get("active"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let scheduler_active = services
            .get("buildmc-ai-scheduler")
            .and_then(|v| v.get("active"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if api_active && scheduler_active {
            break;
        }

        if !api_active {
            match start_local_api_server(state.clone()).await {
                Ok(_) => {
                    started.push("api");
                }
                Err(e) => {
                    errors.push(format!("api attempt {}: {}", attempt, e));
                }
            }
        }
        if !scheduler_active {
            match start_local_scheduler(state.clone()).await {
                Ok(_) => {
                    started.push("scheduler");
                }
                Err(e) => {
                    errors.push(format!("scheduler attempt {}: {}", attempt, e));
                }
            }
        }

        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    }

    let final_services = get_services(state.clone()).await?;
    let api_ok = final_services
        .get("buildmc-ai-api")
        .and_then(|v| v.get("active"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let scheduler_ok = final_services
        .get("buildmc-ai-scheduler")
        .and_then(|v| v.get("active"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    handle
        .emit(
            "service_status",
            serde_json::json!({
                "started": started,
                "errors": errors,
                "api_active": api_ok,
                "scheduler_active": scheduler_ok,
            }),
        )
        .ok();
    Ok(())
}

