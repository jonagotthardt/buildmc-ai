# BuildMC AI — Full Project README

## 1. Vision

BuildMC AI ist eine **lokale, autonom selbstlernende KI** für den BuildMC Launcher.
Sie arbeitet **24/7 allein**, recherchiert Minecraft- und Launcher-relevante Themen, baut
Wissen auf, trainiert ein lokales Sprachmodell und stellt es über die Desktop-App und
den Launcher bereit.

**Wichtig:** Manuelle Eingaben sind **optional**. Wenn ein Nutzer ein Thema eingibt,
wird es **zusätzlich** recherchiert, in die Wissensbasis aufgenommen und in den
Trainingsdatensatz eingespeist. Das System lernt aber auch ohne manuellen Input weiter.

## 2. Kernkonzepte

- **Autonomes Training:** Der Scheduler läuft dauerhaft im Hintergrund und startet
  Research, Crawling, Datengenerierung, Training und Evaluation in konfigurierbaren
  Intervallen.
- **Manuelle Verstärkung:** Nutzer können über die Desktop-App gezielt Themen,
  Fragen, Korrekturen oder Feedback geben. Diese werden zusätzlich verarbeitet und
  ins Training aufgenommen.
- **Knowledge Base:** Alle gecrawlten und manuell hinzugefügten Inhalte werden in
  vektorisierte Chunks gespeichert und durchsucht.
- **Deep Research:** Agentischer Recherche-Workflow (Plan → Suche → Reflexion →
  Zusammenfassung → Report) für komplexe Themen.
- **Model Deployment:** Trainierte Modelle werden nach Evaluation in das GGUF-Format
  exportiert und automatisch als "best_model.gguf" deployed.
- **GPU-First, CPU-Fallback:** Training bevorzugt AMD-GPUs via ROCm (z. B. RX 6600).
  GPU-Training wird nur gestartet, wenn genug VRAM, AC-Strom und Leerlauf vorhanden sind.

## 3. Architektur

```
buildmc-ai/
├── buildmc_ai/
│   ├── api/              # HTTP API (chat, status, controls)
│   ├── crawler/          # Web-Crawler für Minecraft-Quellen
│   ├── kb/               # Knowledge Base + Vektor-DB
│   ├── trainer/          # LoRA/QLoRA Training + Datengenerierung
│   ├── benchmark/        # Modell-Evaluation
│   ├── scheduler/        # 24/7 Orchestrator
│   ├── research/         # Deep Research Agent
│   └── config.py         # zentrale Konfiguration
├── desktop/              # Tauri v2 + React + TailwindCSS Desktop-App
├── data/                 # Rohdaten, KB, Modelle, Datensätze
├── scripts/              # Setup- und Lauf-Skripte
└── systemd/              # User-Service-Dateien
```

## 4. Komponenten im Detail

### 4.1 Scheduler (`buildmc_ai/scheduler/main.py`)

- Startet Research-Phase in konfiguriertem Intervall (z. B. alle 24h).
- Startet Training-Phase, wenn genug neue SFT/DPO-Beispiele vorhanden sind.
- Prüft vor dem Training:
  - PC im Leerlauf (keine Pausen-Prozesse wie Minecraft, OBS, etc.)
  - AC-Strom verbunden (echte System-Batterie, keine Controller)
  - GPU verfügbar (falls `require_gpu=true`)
  - GPU-VRAM und Temperaturen im grünen Bereich
- Deployed bessere Modelle automatisch.

### 4.2 Crawler (`buildmc_ai/crawler/`)

- Besucht konfigurierte Quellen (Minecraft Wiki, Fabric Wiki, Modrinth, CurseForge,
  Patch Notes, Launcher-Dokumentation).
- Respektiert Robots.txt, nutzt Caching und Wiederholungsversuche.
- Speichert Rohdaten in `data/raw/crawl.json`.
- Unterstützt manuell hinzugefügte URLs aus der Desktop-App.

### 4.3 Knowledge Base (`buildmc_ai/kb/`)

- Lädt `crawl.json` und zerlegt Texte in überlappende Chunks.
- Erzeugt Embeddings mit `sentence-transformers/all-MiniLM-L6-v2`.
- Speichert Chunks in `data/kb/documents/chunks.json`.
- Bietet semantische Suche via Cosine Similarity.
- Wird für Chat, Deep Research und Datengenerierung genutzt.

### 4.4 Trainer (`buildmc_ai/trainer/`)

- **Datengenerierung:**
  - `generate_sft_from_kb`: Erzeugt Instruction-Response-Paare aus der KB.
  - `generate_dpo_from_feedback`: Erzeugt DPO-Paare aus Chat-Feedback (Daumen hoch/runter + Korrektur).
- **Training:**
  - Unsloth-basiertes LoRA/QLoRA-Training.
  - Base-Modelle: Phi-4-mini-instruct, Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct.
  - Konfigurierbar: LoRA rank/alpha, LR, Batch, Epochen, Seq-Length, GPU/CPU.
- **Export:** Konvertiert beste LoRA-Adapter + Base-Modell zu GGUF.

### 4.5 Benchmark (`buildmc_ai/benchmark/`)

- Bewertet Modelle auf einem internen Test-Set.
- Vergleicht neues Modell mit aktuellem Best-Modell.
- Deployed nur Modelle, die den Score verbessern.

### 4.6 API Server (`buildmc_ai/api/server.py`)

- Leichter HTTP-Server auf `localhost:8787`.
- Endpunkte:
  - `/status` — Modell-Status
  - `/chat` — Chat-Inferenz via llama-cpp-python
  - `/config` — Konfiguration laden/speichern
  - `/system/stats` — CPU/RAM/GPU/VRAM
  - `/logs` — Scheduler-Logs
  - `/training/start`, `/training/stop`, `/training/status`
  - `/crawl/start`, `/crawl/stop`, `/crawl/status`
  - `/kb/search`, `/kb/stats`
  - `/research/start`, `/research/status`
  - `/feedback` — DPO-Feedback speichern
  - `/models`, `/models/deploy`
  - `/services` — systemd-Status/Steuerung

### 4.7 Deep Research Agent (`buildmc_ai/research/deep_research.py`)

Agentischer Recherche-Workflow:

1. **Plan:** Generiert Unterfragen und Suchbegriffe aus dem Nutzerthema.
2. **Search:** Führt semantische Suche in der lokalen KB durch.
3. **Self-Reflect:** Prüft, ob Lücken in den Antworten verbleiben, und generiert Folgefragen.
4. **Summarize & Rerank:** Fasst die relevantesten Chunks zusammen und sortiert sie.
5. **Write:** Erzeugt einen strukturierten Markdown-Report mit Quellenangaben.

Aktuell offline/lokal. Web-Suche ist für spätere Versionen vorgesehen.

### 4.8 Desktop App (`desktop/`)

- **Tauri v2** + **React 18** + **TailwindCSS**.
- **Seiten:** Dashboard, Training, Crawling & KB, Deep Research, Chat, Models, Settings.
- **Kommunikation:**
  - Bevorzugt systemd-Services (`buildmc-ai-scheduler`, `buildmc-ai-api`).
  - Falls Services nicht aktiv: Startet Python-Prozesse als Fallback.
- **Pakete:** `.deb` und `.AppImage` für Linux.

## 5. Datenfluss

```
[Crawler] ──► [Knowledge Base] ──► [Dataset Generator]
                                      │
                                      ▼
[Feedback] ──► [DPO Generator] ──► [Trainer]
                                      │
                                      ▼
                              [Benchmark]
                                      │
                                      ▼
                              [GGUF Export]
                                      │
                                      ▼
[API Server] ◄── [Best Model] ◄── [Deployer]
      │
      ▼
[Desktop App / Launcher Chat]
```

## 6. Autonomer vs. Manueller Modus

| Modus | Beschreibung |
|-------|--------------|
| Autonom | Scheduler läuft 24/7. Research und Training starten automatisch in Intervallen. |
| Manuell | Nutzer gibt Thema/Frage/Korrektur ein. Inhalt wird recherchiert und zusätzlich ins Training aufgenommen. |
| Hybrid | Standard-Modus. Autonomes Lernen + manuelle Verstärkung bei Bedarf. |

## 7. Konfiguration (`config.yaml`)

- `research.interval_hours` — Research-Intervall.
- `training.interval_hours` — Trainings-Intervall.
- `training.min_new_examples` — Mindestanzahl neuer SFT-Beispiele vor Training.
- `training.base_model`, `lora_rank`, `lora_alpha`, `learning_rate`, etc.
- `training.pause_while_processes` — Prozesse, die Training pausieren.
- `knowledge_base.*` — KB-Pfade, Chunk-Größe, Overlap.
- `app.api_port` — API-Port.

## 8. Hardware & Umgebung

- **Empfohlen:** AMD RX 6600 8 GB VRAM oder ähnlich für 3B-Modell-LoRA.
- **Minimum:** CPU-Training mit ausreichend RAM möglich, aber langsamer.
- **Linux:** Linux Mint / Ubuntu mit ROCm 6.2, PyTorch 2.5.1+rocm6.2.
- **Python:** Virtuelle Umgebung in `.venv/`, eingerichtet via `setup_linux.sh`.

## 9. Installation & Start

```bash
# Einmalig
bash setup_linux.sh

# systemd Services aktivieren
systemctl --user enable --now buildmc-ai-scheduler
systemctl --user enable --now buildmc-ai-api

# Desktop App (falls nicht über .deb installiert)
cd desktop
npm install
cargo tauri build --bundles deb
sudo dpkg -i target/release/bundle/deb/BuildMC\ AI_0.1.0_amd64.deb
```

## 10. Roadmap & Forschungsfelder

Für externe Recherche (z. B. via ChatGPT/OpenAI) sind folgende Bereiche interessant:

- **Autonomes Agent-Training:** Wie kann ein lokales Modell kontinuierlich aus eigenen
  Outputs und KB-Updates lernen, ohne Catastrophic Forgetting?
- **Retrieval-Augmented Generation (RAG):** Verbesserung von Chat-Qualität durch
  bessere Chunking-Strategien, Re-Ranking und Hybrid-Suche (Keyword + Embedding).
- **Deep Research mit Web:** Integration von Web-Search APIs, Crawl-Planung,
  Quellenbewertung, Zitation.
- **DPO/RLHF aus Feedback:** Automatische Erzeugung von DPO-Paaren aus Chat-Feedback.
- **Modelle für lokale Inferenz:** Vergleich kleiner Modelle (Phi-4-mini, Qwen2.5-3B,
  Llama-3.2-3B, Gemma-2B) für Minecraft-Fachwissen.
- **Evaluation:** Automatische Benchmarks für Faktengenauigkeit, Coding, Anleitungen.
- **Ressourcenmanagement:** Dynamische Trainingspausen bei Hitze, Lärm, Spielen, Renderjobs.
- **Multimodales Lernen:** Einbindung von Screenshots, Crafting-Rezepten, Videos.
- **Föderiertes Lernen:** Zusammenführen von Lernergebnissen mehrerer BuildMC-Nutzer.
- **Sicherheit & Moderation:** Filtern von schädlichen oder urheberrechtlich problematischen Inhalten.

## 11. Forschungsfragen für ChatGPT/OpenAI

Nutze diese Fragen, um eine detaillierte Roadmap, Rechercheplan oder Feature-Liste zu erhalten:

1. "Welche State-of-the-Art-Methoden gibt es für kontinuierliches lokales LLM-Training auf Consumer-Hardware?"
2. "Wie implementiert man einen autonomen Research-Agenten, der iterativ plant, sucht und Reporte schreibt?"
3. "Welche Open-Source-Modelle (3B–7B) sind aktuell am besten für Minecraft-Wissen und technische Anleitungen?"
4. "Wie baut man ein effektives RAG-System für technische Dokumentation mit kleinem Embedding-Modell?"
5. "Welche DPO- und RLHF-Techniken funktionieren mit lokalen 3B–7B Modellen ohne riesige Reward-Modelle?"
6. "Wie evaluiert man lokale Sprachmodelle für Faktengenauigkeit, Coding und Anleitungen?"
7. "Was sind die besten Strategien für Chunking, Re-Ranking und Kontextkompression in technischen Knowledge Bases?"
8. "Wie kann man Web-Suche sicher und kostengünstig in einen lokalen Research-Agenten integrieren?"
9. "Welche Hardware-Monitoring-Strategien nutzt man, um Training nur bei ausreichend Leerlauf und Kühlung zu starten?"
10. "Wie schützt man ein autonomes KI-System vor schädlichen Crawl-Inhalten und Urheberrechtsproblemen?"

## 12. Mitwirken / Design-Prinzipien

- Lokale Ausführung hat Vorrang vor Cloud-APIs.
- Autonomes Lernen hat Vorrang, manuelle Eingaben sind Zusatzverstärkung.
- Training nur bei ausreichend Ressourcen und Leerlauf.
- Alle Daten bleiben auf dem Nutzer-PC.
- Modularität: Jede Phase (Crawl, KB, Train, Eval, Deploy) ist austauschbar.
