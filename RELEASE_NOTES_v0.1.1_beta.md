# BuildMC AI v0.1.1 Developer Beta

## 🚀 Erstes Developer Beta Release

Willkommen zur ersten öffentlichen Developer Beta von **BuildMC AI** – deinem KI-Assistenten für Minecraft, Modding und BuildMC-Projekte.

## ✅ Neue Features & Fixes

### Wichtige Bugfixes
- **Fix für `os error 448` / `.venv` Reparse Points:** Die App verwendet jetzt `canonicalize()`, um Junctions/Symlinks in der Python-Umgebung korrekt aufzulösen. Services starten jetzt zuverlässig aus der installierten MSI-Version.
- **Taskbar-Icon:** Installierte MSI-Version (`C:\Program Files\BuildMC AI\buildmc-ai-desktop.exe`) kann jetzt korrekt an die Taskbar angeheftet werden.

### Training
- **Max Steps:** Training läuft jetzt in kontrollierten Batches (Default: `500` Steps) statt alle 30.000+ SFT-Examples auf einmal zu verarbeiten.
- **Live-Status:** `logging_steps=1` sorgt dafür, dass Step, Loss, Epoch und ETA in der UI aktualisiert werden.
- **Base Model Dropdown:** Base Model kann in Training und Settings jetzt bequem aus einer Liste ausgewählt werden (SmolLM, Phi-4-mini, Qwen, TinyLlama).
- **Max Steps Field:** Neue konfigurierbare Option in Training und Settings.

### Services
- Robusteres `project_dir()` Path-Resolution für Entwicklungs- und Installationsumgebung.
- Detaillierte Fehlermeldungen beim Starten von API Server, Scheduler und Training.

## 📦 Installation

1. MSI herunterladen: `BuildMC AI_0.1.1_x64_en-US.msi`
2. Doppelklicken und Admin-Bestätigung geben
3. App startet über `C:\Program Files\BuildMC AI\buildmc-ai-desktop.exe`
4. Altes Taskbar-Icon abheften, installierte Exe neu anheften (falls vorher eine Dev-Version gepinnt war)

## ⚠️ Bekannte Einschränkungen (Beta)

- **Training auf DirectML ist langsam:** Bei AMD RX 6600 mit DirectML kann ein Step 10–15 Minuten dauern. Für produktives Training wird WSL2 + ROCm empfohlen.
- **Training Status:** Step/Loss werden erst angezeigt, nachdem die erste Batch-Accumulation abgeschlossen ist (4 Gradient-Accumulation-Steps).
- **HF_TOKEN:** Nicht-authentifizierte HuggingFace-Downloads haben niedrigere Rate-Limits. Ein optionaler Token beschleunigt Modell-Downloads.

## 🔧 Systemanforderungen

- Windows 10/11 x64
- Python 3.10 virtuelle Umgebung (`.venv`) im Projektverzeichnis
- Für GPU-Training: DirectML-fähige AMD/Intel/NVIDIA GPU oder WSL2 + ROCm

## 📝 Hinweis

Dies ist eine **Developer Beta**. Es wird empfohlen, vor regelmäßigem Einsatz Backups der `data/`- und `config.yaml`-Dateien zu machen.

---

**Released:** 07.07.2026
