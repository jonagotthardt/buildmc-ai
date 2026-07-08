use portable_pty::{native_pty_system, CommandBuilder, PtySize};
use std::io::{Read, Write};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use tauri::Emitter;
#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

pub struct TerminalManager {
    child: Arc<Mutex<Option<Box<dyn portable_pty::Child + Send>>>>,
    input_tx: Arc<Mutex<Option<mpsc::Sender<Vec<u8>>>>>,
    pid: Arc<Mutex<Option<u32>>>,
}

impl Default for TerminalManager {
    fn default() -> Self {
        Self {
            child: Arc::new(Mutex::new(None)),
            input_tx: Arc::new(Mutex::new(None)),
            pid: Arc::new(Mutex::new(None)),
        }
    }
}

impl TerminalManager {
    pub fn start_training(
        &self,
        app: tauri::AppHandle,
        python: &str,
        script: &str,
        cwd: &str,
    ) -> Result<u32, String> {
        // If already running, return existing pid.
        if let Some(pid) = *self.pid.lock().unwrap() {
            return Ok(pid);
        }

        let pty_system = native_pty_system();
        let pair = pty_system
            .openpty(PtySize {
                rows: 24,
                cols: 80,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| e.to_string())?;

        // Spawn the training script directly in the PTY instead of wrapping it in
        // PowerShell. This avoids PowerShell console-host DLL initialization failures
        // (0xc0000142) that can occur when spawning powershell.exe inside a ConPTY.
        let mut cmd = CommandBuilder::new(python);
        cmd.arg(script);
        cmd.cwd(cwd);

        let child = pair.slave.spawn_command(cmd).map_err(|e| e.to_string())?;
        let pid = child.process_id().ok_or("could not get process id")?;

        let reader = pair.master.try_clone_reader().map_err(|e| e.to_string())?;
        let writer = pair.master.take_writer().map_err(|e| e.to_string())?;

        let (tx, rx) = mpsc::channel::<Vec<u8>>();

        // Input thread: receives bytes from the frontend and writes them to the PTY.
        thread::spawn(move || {
            let mut writer: Box<dyn Write + Send> = writer;
            while let Ok(data) = rx.recv() {
                if writer.write_all(&data).is_err() {
                    break;
                }
                if writer.flush().is_err() {
                    break;
                }
            }
        });

        // Output thread: reads bytes from the PTY and forwards them to the frontend.
        let child_arc = self.child.clone();
        *child_arc.lock().unwrap() = Some(child);
        let app_clone = app.clone();
        thread::spawn(move || {
            let mut reader: Box<dyn Read + Send> = reader;
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let _ = app_clone.emit("terminal-output", buf[..n].to_vec());
                    }
                    Err(_) => break,
                }
            }
            // Emit a sentinel so the UI knows the terminal closed.
            let _ = app.emit("terminal-output", Vec::<u8>::new());
            let _ = child_arc.lock().unwrap().take();
        });

        *self.input_tx.lock().unwrap() = Some(tx);
        *self.pid.lock().unwrap() = Some(pid);

        Ok(pid)
    }

    pub fn send_input(&self, data: Vec<u8>) -> Result<(), String> {
        let tx = self.input_tx.lock().unwrap();
        if let Some(tx) = tx.as_ref() {
            tx.send(data).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn stop(&self) -> Result<(), String> {
        let pid = self.pid.lock().unwrap().take();
        *self.input_tx.lock().unwrap() = None;
        if let Some(child) = self.child.lock().unwrap().take() {
            // portable-pty's Child trait has no kill method; use the Windows taskkill.
            #[cfg(target_os = "windows")]
            if let Some(pid) = pid {
                let _ = std::process::Command::new("taskkill")
                    .args(["/T", "/F", "/PID", &pid.to_string()])
                    .creation_flags(0x08000000)
                    .output();
            }
            // Drop the child handle so the PTY is closed.
            drop(child);
        }
        Ok(())
    }
}
