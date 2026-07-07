# BuildMC AI Desktop

Tauri v2 + React + TailwindCSS Desktop-App für BuildMC AI.

## Funktionen

- **Dashboard:** Live-Status, System-Monitoring (CPU/RAM/GPU/VRAM), Logs.
- **Training:** Manuelles Starten/Stoppen, GPU/CPU-Wahl, Hyperparameter, Fortschritt.
- **Crawling & KB:** Manuelles Crawling, KB-Suche, Statistiken.
- **Deep Research:** Agentischer Research-Workflow (Plan → Suche → Reflexion → Report).
- **Chat:** Chat mit dem aktuellen Modell (via API-Server).
- **Models:** Modell-Deployment, verfügbare GGUF-Modelle.
- **Settings:** Konfiguration, systemd-Service-Steuerung.

## Kommunikation

Die App nutzt bevorzugt die bestehenden systemd-User-Services:

- `buildmc-ai-scheduler.service`
- `buildmc-ai-api.service`

Falls die Services nicht aktiv sind, startet die App automatisch die Python-
Backend-Prozesse als Fallback (`run_api_server.sh`, `run_scheduler.sh`).

## Build

```bash
cd desktop
npm install

# .deb
cargo tauri build --bundles deb

# .AppImage (workaround für ROCm-Symlink-Zyklus auf Linux Mint/Ubuntu)
bash scripts/build_appimage_linux.sh
```

## Installieren

```bash
# .deb
sudo dpkg -i releases/BuildMC\ AI_0.1.0_amd64.deb

# .AppImage
chmod +x releases/BuildMC\ AI_0.1.0_amd64.AppImage
./releases/BuildMC\ AI_0.1.0_amd64.AppImage
```

## Voraussetzungen

- Python-venv im Projektroot mit ROCm-PyTorch
- `setup_linux.sh` ausgeführt
- systemd-User-Services eingerichtet (optional, aber empfohlen)
