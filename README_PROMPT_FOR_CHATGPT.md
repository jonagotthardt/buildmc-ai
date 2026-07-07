# PROMPT: Erstelle eine autonome Recherche-Aufgabenliste für BuildMC AI

Du bist ein technischer Architekt und KI-Researcher. Ich habe ein Projekt namens **BuildMC AI** — eine lokale, autonom selbstlernende KI für den BuildMC Launcher.

## Wichtigste Anforderung

BuildMC AI soll **NICHT** darauf warten, dass ein Nutzer manuell eingibt, was recherchiert werden soll. Sie soll **autonom 24/7 recherchieren** und sich ständig weiterbilden. Manuelle Eingaben sind nur **zusätzliche Verstärkung**, kein Muss.

## Aufgabe für dich

Erstelle auf Basis dieser Projektbeschreibung eine **extrem ausführliche, strukturierte, automatisch abarbeitbare Recherche-Aufgabenliste** für BuildMC AI. Die Liste soll so detailliert sein, dass das System für die nächsten Jahre ohne menschliches Zutun recherchieren kann.

## Was BuildMC AI tun soll

1. **24/7 autonom recherchieren** über Minecraft, Modding, Launcher, Java, Linux, GPU, KI-Training.
2. **Knowledge Base aufbauen** aus verlässlichen Quellen.
3. **Trainingsdaten generieren** aus der Knowledge Base.
4. **Lokales LLM trainieren** (LoRA/QLoRA, 3B–7B Modelle).
5. **Modell deployen** als GGUF für Chat in der Desktop-App und im Launcher.
6. **Sich selbst verbessern** durch Feedback, Evaluation, Deep Research.

## Gewünschte Ausgabe

Gib mir eine Markdown-Datei zurück mit folgenden Abschnitten. Jeder Abschnitt muss extrem detailliert sein — mindestens 20–50 konkrete Unterpunkte pro Hauptbereich, insgesamt 1000+ Themen.

### 1. Dauerhafte autonome Recherchebereiche (24/7)

Liste alle Hauptbereiche, die BuildMC AI **ständig** und **automatisch** recherchieren soll. Beispiel:

- Minecraft-Updates (Snapshots, Releases, Changelogs, experimental features)
- Minecraft-Modding (Fabric, Forge, NeoForge, Quilt, Modloader-Versionen, API-Änderungen)
- Minecraft-Server (Paper, Spigot, Bukkit, Velocity, BungeeCord, Server-Optimierung)
- Minecraft-Performance (FPS, Lag, Chunk-Loading, Render-Distanz, JVM-Flags, G1GC, ZGC)
- Java-Versionen für Minecraft (8, 11, 16, 17, 21, 23, 25, LTS, JRE vs JDK)
- Linux-Gaming (Proton, Wine, Lutris, Heroic, GameMode, Feral GameMode, MangoHud)
- GPU-Beschleunigung (ROCm, CUDA, Vulkan, OpenGL, Mesa-Treiber, AMD vs NVIDIA vs Intel)
- Launcher-Technologie (Tauri, Electron, Rust, React, TailwindCSS, Svelte, Qt)
- Lokale KI-Modelle (Phi-4, Llama-3.2, Qwen2.5, Gemma, Mistral, TinyLlama)
- KI-Training (LoRA, QLoRA, Unsloth, Axolotl, Transformers, PEFT, DPO, RLHF)
- KI-Inferenz (llama.cpp, llama-cpp-python, vLLM, ollama, koboldcpp)
- RAG-Systeme (Embedding-Modelle, Chunking, Re-Ranking, Vektor-DBs, Hybrid-Search)
- Deep Research Agenten (autonomes Planning, Iteratives Search, Self-Reflection, Report Writing)
- Datensätze für Minecraft (Instruction-Tuning, DPO, SFT, Q&A, Code, Troubleshooting)

### 2. Konkrete Themenkataloge für autonomes Crawling

Für jeden Hauptbereich eine **massive Liste an URLs, Keywords, Begriffen und Fragen**, die das System automatisch crawlen soll.

Zum Beispiel für Minecraft Redstone:
- Redstone Comparator, Repeater, Observer, Hopper, Dropper, Dispenser
- Block Update Detector (BUD), Zero-Tick, One-Tick, Piston, Sticky Piston
- Slime Block, Honey Block, Observer Clock, Redstone Torch, Torch Burnout
- Item Elevator, Mob Farm, Auto-Sorter, Super Smelter, Zero-Tick Farm

Wiederhole dieses Muster für:
- Redstone
- Bauen / Architektur
- Commands / Command Blocks / Functions / Datapacks
- Survival / Hardcore
- PvP / PvE
- Server Administration
- Modding (Fabric, Forge, NeoForge)
- Performance & Optimierung
- Shader & Resource Packs
- Minecraft Launcher-Integration
- Java & Betriebssysteme
- Hardware & GPU
- Lokale KI-Trainings-Pipeline
- Chat & Inferenz
- Knowledge Base & RAG

### 3. Autonomes Daten-Generierungs-Repertoire

Welche Arten von Trainingsdaten soll BuildMC AI aus der Knowledge Base automatisch generieren?

- Frage-Antwort-Paare (Q&A)
- How-To-Anleitungen (Schritt-für-Schritt)
- Troubleshooting-Dialoge (Problem → Diagnose → Lösung)
- Code-Beispiele (Datapacks, Functions, MCFunction, Snippets)
- Vergleiche (X vs Y)
- Faktenlisten (Top 10, Common Mistakes, Best Practices)
- Konversationsbeispiele (Nutzer-Assistent-Chat)
- DPO-Paare aus Feedback (gute vs. schlechte Antwort)

### 4. Autonomes Verbesserungs-Repertoire

Was soll das System laufend selbst optimieren?

- Bessere Chunking-Strategien
- Bessere Embedding-Modelle
- Bessere Prompts für Datengenerierung
- Bessere Prompts für Deep Research
- Bessere Trainings-Hyperparameter
- Bessere Evaluations-Fragen
- Bessere Filter für schlechte Quellen
- Bessere DPO-Paare aus Chat-Feedback
- Bessere Fehlerbehandlung
- Bessere Logging & Monitoring

### 5. Quellen-Ranking & Vertrauenswürdigkeit

Welche Quellen sind für BuildMC AI besonders vertrauenswürdig und sollten priorisiert werden?

- Offizielle Minecraft Wiki (minecraft.wiki / minecraft.fandom.com)
- Fabric Wiki / Forge Docs / NeoForge Docs
- Modrinth / CurseForge Mod-Seiten
- GitHub-Repositories bekannter Mods
- PaperMC / Spigot / BungeeCord Docs
- Minecraft.net Patch Notes
- Stack Overflow / Stack Exchange (Game Development, Arqade)
- Reddit (r/Minecraft, r/feedthebeast, r/admincraft)
- YouTube-Tutorial-Transkripte (optional, wenn erlaubt)
- Offizielle Dokumentationen (Java, Python, ROCm, PyTorch, Tauri)

### 6. Negative Beispiele & Ausschlusskriterien

Was soll BuildMC AI NICHT lernen?

- Cheats, Hacks, Exploits, die Multiplayer-Server schädigen
- Urheberrechtlich geschützte Inhalte ohne Lizenz
- NSFW, gewaltverherrlichende oder toxische Inhalte
- Veraltete Informationen ohne Versionskontext
- Spekulationen ohne Quellenangabe
- Werbung oder kommerzielle Verkaufsseiten ohne Mehrwert

### 7. Langfristige Lernziele (12–36 Monate)

Was soll BuildMC AI in 1–3 Jahren können?

- Jede Minecraft-Frage beantworten ( vanilla, modded, server, redstone, commands )
- Komplette Modding-Anleitungen schreiben
- Fehler in Crash-Logs erkennen und Lösungen vorschlagen
- Optimalen Java-Args für jede Minecraft-Version empfehlen
- Optimale Mod-Kombinationen für Performance vorschlagen
- Selbstständig neue Minecraft-Versionen analysieren
- Eigene Trainingsdaten aus Chat-Feedback verbessern
- Kollaborativ mit anderen BuildMC-Instanzen lernen (föderiert)

### 8. Ausgabeformat für die eingepflanzte README

Die finale README sollte so strukturiert sein, dass BuildMC AI sie direkt parsen kann:

- Klare Hauptkategorien
- Jede Kategorie hat eine Liste an `research_topics`
- Jede Kategorie hat eine Liste an `keywords_for_crawl`
- Jede Kategorie hat eine Liste an `question_templates`
- Jede Kategorie hat eine Liste an `source_urls`
- Jede Kategorie hat eine Priorität (`high`, `medium`, `low`)
- Jede Kategorie hat eine Aktualisierungshäufigkeit (`daily`, `weekly`, `monthly`, `per_release`)

## Stil

- Sei konkret, nicht abstrakt.
- Gib echte Minecraft-Begriffe, Mod-Namen, Versionsnummern, JVM-Flags, Dateinamen.
- Sei so ausführlich wie möglich — mehr ist besser.
- Vermeide Platzhalter wie "etc." oder "andere Themen". Lieber 50 weitere konkrete Punkte.
- Schreibe in Markdown.

## Ziel

Am Ende soll BuildMC AI eine riesige, geordnete Liste an Themen haben, die sie **autonom und endlos** recherchieren kann, ohne dass ein Mensch eingreifen muss.
