"""Autonomous research catalog for BuildMC AI.

This module defines the knowledge domains BuildMC AI should continuously research.
The catalog is structured around user questions rather than technologies.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
import json
from pathlib import Path


@dataclass
class ResearchTopic:
    name: str
    description: str
    keywords: List[str] = field(default_factory=list)
    question_templates: List[str] = field(default_factory=list)
    source_urls: List[str] = field(default_factory=list)
    start_pages: List[str] = field(default_factory=list)


@dataclass
class ResearchCategory:
    name: str
    priority: str  # high, medium, low
    refresh: str   # daily, weekly, monthly, per_release
    description: str
    topics: List[ResearchTopic] = field(default_factory=list)


# --- CATEGORY 1: Minecraft Error Diagnosis ---
ERROR_DIAGNOSIS = ResearchCategory(
    name="Minecraft Error Diagnosis",
    priority="high",
    refresh="weekly",
    description="Everything needed to read crash logs, identify mod conflicts, and suggest fixes.",
    topics=[
        ResearchTopic(
            name="Crash Reports",
            description="How to read and interpret Minecraft crash report files",
            keywords=[
                "crash report", "crash-report", "latest.log", "hs_err_pid", "stacktrace",
                "exception", "root cause", "mod conflict", "exit code", "launchwrapper",
                "mixin error", "fabric loader error", "forge error", "neoforge error",
                "quilt error", "missing dependency", "dependency conflict", "duplicate mods",
                "duplicate ids", "registry error", "datapack error", "world corruption",
                "resource pack error", "shader error", "driver error", "opengl error",
                "vulkan error", "lwjgl error", "memory leak", "outofmemoryerror",
                "stackoverflowerror", "illegalstateexception", "nullpointerexception",
                "classnotfoundexception", "nosuchmethoderror", "verifyerror", "linkageerror",
                "unsupportedclassversionerror", "invalidmixinexception", "injection failure",
                "fabric entrypoint error", "asm error", "bytecode conflict",
            ],
            question_templates=[
                "What does this crash report mean?",
                "Which mod caused the crash?",
                "How to fix Exit Code {code}?",
                "What is a Mixin conflict?",
                "Why does my world crash on startup?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Crash",
                "https://fabricmc.net/wiki/tutorial:reading_logs",
                "https://docs.minecraftforge.net/en/latest/gettingstarted/",
            ],
            start_pages=[
                "/w/Crash", "/w/Tutorials/How_to_read_a_crash_report",
                "/w/Tutorials/Recover_corrupted_saved_world_data",
            ],
        ),
        ResearchTopic(
            name="latest.log Analysis",
            description="How to read the latest.log, debug.log and other launcher logs",
            keywords=[
                "latest.log", "debug.log", "launcher_log.txt", "fabric-loader.log",
                "server.log", "jvm.log", "logs folder", "loading order", "registry setup",
                "warn", "error", "fatal", "performance hint", "jvm argument", "ram", "cpu",
                "gpu", "mod list", "load time", "freeze", "world generation problem",
                "chunk error", "network error", "authentication error", "microsoft login error",
            ],
            question_templates=[
                "What does this log error mean?",
                "Why is my game freezing during loading?",
                "How to find the mod causing a warning?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Log",
                "https://fabricmc.net/wiki/tutorial:reading_logs",
            ],
            start_pages=["/w/Log", "/w/Tutorials/How_to_read_a_crash_report"],
        ),
        ResearchTopic(
            name="Exit Codes",
            description="Common Minecraft and Java exit codes with causes and solutions",
            keywords=[
                "exit code 1", "exit code 0", "exit code -1", "exit code -1073741819",
                "exit code -805306369", "exit code 1073741819", "exit code -1073740791",
                "exit code -1073740771", "exit code -1073740940", "exit code 137",
                "exit code 143", "exit code 9", "exit code 255", "sigkill", "sigsegv",
            ],
            question_templates=[
                "What is Minecraft Exit Code {code}?",
                "How to fix Exit Code 1?",
                "Why does Minecraft close with Exit Code -1073741819?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/How_to_read_a_crash_report",
                "https://help.minecraft.net/hc/en-us/articles/",
            ],
            start_pages=["/w/Tutorials/How_to_read_a_crash_report"],
        ),
        ResearchTopic(
            name="Shader & Graphics Issues",
            description="Common shader and rendering errors, OpenGL, Iris, OptiFine, Oculus",
            keywords=[
                "shader", "optifine", "iris", "oculus", "shaders mod", "seus", "complementary shaders",
                "sildurs shaders", "bsl shaders", "chocapic13", "shader error", "opengl error",
                "framebuffer", "invalid program", "gbuffers", "composite", "deferred", "shadow map",
                "renderdoc", "iris failed to load", "shader pack", "resource pack shader",
            ],
            question_templates=[
                "Why are my shaders crashing?",
                "How to fix OpenGL error in Minecraft?",
                "Iris vs OptiFine shaders?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Shader",
                "https://irisshaders.net/",
                "https://optifine.net/downloads",
            ],
            start_pages=["/w/Shader", "/w/OptiFine", "/w/Tutorials/Updating_video_card_drivers"],
        ),
        ResearchTopic(
            name="Datapack & Resource Pack Errors",
            description="Errors caused by custom datapacks, resource packs, and data files",
            keywords=[
                "datapack error", "resource pack error", "pack failed", "data pack validation",
                "invalid json", "missing pack.mcmeta", "pack format", "resource reload failed",
                "failed to load advancements", "failed to load loot tables", "failed to load recipes",
                "function not found", "namespace", "resource location", "invalid character",
                "texture not found", "model not found", "blockstate not found", "sound not found",
            ],
            question_templates=[
                "Why does my datapack not load?",
                "How to fix resource pack errors?",
                "What is pack format version?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Data_pack",
                "https://minecraft.wiki/w/Resource_pack",
                "https://minecraft.wiki/w/Tutorials/Creating_a_resource_pack",
            ],
            start_pages=["/w/Data_pack", "/w/Resource_pack", "/w/Tutorials/Creating_a_data_pack"],
        ),
        ResearchTopic(
            name="Authentication & Online Errors",
            description="Login errors, Microsoft account, Realms, multiplayer connection issues",
            keywords=[
                "microsoft login", "mojang login", "authentication error", "failed to login",
                "invalid session", "not authenticated", "multiplayer disabled", "realms error",
                "connection timed out", "io.netty", "disconnected", "kick message", "ban",
                "java.net", "connectexception", "unknown host", "proxy error", "firewall",
                "port forwarding", "nat", "server not reachable", " realms closed",
            ],
            question_templates=[
                "How to fix Microsoft login error?",
                "Why can't I connect to the server?",
                "What is invalid session?",
            ],
            source_urls=[
                "https://help.minecraft.net/hc/en-us",
                "https://minecraft.wiki/w/Server",
            ],
            start_pages=["/w/Server", "/w/Tutorials/Setting_up_a_server"],
        ),
        ResearchTopic(
            name="World Corruption & Recovery",
            description="How to recover corrupted worlds, restore backups, and fix region files",
            keywords=[
                "world corruption", "corrupted chunk", "region file", "mca file", "level.dat",
                "level.dat old", "level.dat new", "playerdata", "uuid", "region folder",
                "anvil format", "chunk reset", "world recovery", "backup", "restore world",
                "region fixer", "mcaselector", "amulet editor", "chunky", "worldedit rollback",
            ],
            question_templates=[
                "How to fix a corrupted Minecraft world?",
                "How to restore a world from backup?",
                "What is level.dat?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Region_file_format",
                "https://minecraft.wiki/w/Tutorials/Recover_corrupted_saved_world_data",
            ],
            start_pages=["/w/Region_file_format", "/w/Tutorials/Recover_corrupted_saved_world_data"],
        ),
        ResearchTopic(
            name="Mod Compatibility",
            description="Which mods work together, which conflict, and known incompatibilities",
            keywords=[
                "mod compatibility", "incompatible mods", "known bugs", "recommended mods",
                "alternatives", "performance", "ram usage", "known crashes", "sodium",
                "iris", "optifine", "fabric api", "forge api", "neoforge api", "quilt api",
                "mod menu", "cloth config", "yet another config lib", "owo lib",
                "architectury", "trinkets", "geckolib", "patchouli", "jei", "rei", "emi",
                "journey map", "xaeros minimap", "wthit", "jade", "appleskin", "hwyla",
            ],
            question_templates=[
                "Does {mod_a} work with {mod_b}?",
                "What are known incompatibilities of Sodium?",
                "Which mod is an alternative to OptiFine on Fabric?",
            ],
            source_urls=[
                "https://modrinth.com/",
                "https://www.curseforge.com/minecraft/mc-mods",
                "https://fabricmc.net/wiki/tutorial:mods",
            ],
            start_pages=[
                "/wiki/tutorial:mods",
                "/wiki/tutorial:performance",
                "/wiki/tutorial:optifine_alternatives",
            ],
        ),
    ],
)

# --- CATEGORY 2: Java & JVM ---
JAVA_JVM = ResearchCategory(
    name="Java & JVM",
    priority="high",
    refresh="monthly",
    description="Java versions, JVM flags, garbage collectors, and performance tuning for Minecraft.",
    topics=[
        ResearchTopic(
            name="JVM Flags for Minecraft",
            description="Which JVM flags improve Minecraft performance and stability",
            keywords=[
                "jvm flags", "java arguments", "xmx", "xms", "xmn", "metaspace",
                "maxmetaspacesize", "g1gc", "zgc", "shenandoah", "generational zgc",
                "parallelgc", "cms", "useg1gc", "usezgc", "useshenandoahgc",
                "aikar flags", "minecraft java args", "largepages", "uselargepages",
                "dfile encoding", "djava.awt.headless", "noverify", "alwaysact",
            ],
            question_templates=[
                "What are the best JVM arguments for Minecraft?",
                "How much RAM should I allocate to Minecraft?",
                "Which Garbage Collector is best for Minecraft?",
            ],
            source_urls=[
                "https://aikar.co/2018/07/02/tuning-the-jvm-g1gc-garbage-collector-flags-for-minecraft/",
                "https://minecraft.wiki/w/Tutorials/Performance",
            ],
            start_pages=["/w/Tutorials/Performance", "/w/Tutorials/Lag", "/w/Tutorials/Java"],
        ),
        ResearchTopic(
            name="Java Versions for Minecraft",
            description="Which Java version is required for each Minecraft release",
            keywords=[
                "java 8", "java 11", "java 16", "java 17", "java 21", "java 23", "java 25",
                "jre", "jdk", "openjdk", "temurin", "microsoft build of openjdk", "oracle",
                "graalvm", "lts", "minecraft java version", "1.16.5 java", "1.18.2 java",
                "1.20.1 java", "1.21 java",
            ],
            question_templates=[
                "Which Java version do I need for Minecraft {version}?",
                "Can I use Java 21 for Minecraft 1.20.1?",
                "Java 8 vs Java 17 for Minecraft?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Java",
                "https://docs.oracle.com/en/java/",
                "https://adoptium.net/",
            ],
            start_pages=["/w/Java", "/w/Tutorials/Performance"],
        ),
        ResearchTopic(
            name="JVM Internals",
            description="Heap, GC regions, class loading, JIT compilation, and native memory",
            keywords=[
                "heap", "eden", "survivor", "old gen", "metaspace", "classloader",
                "bootstrap classloader", "app classloader", "jit", "aot", "graalvm",
                "bytecode", "class file", "native memory", "direct memory", "unsafe",
                "safepoint", "thread dump", "jvm crash", "java flight recorder",
            ],
            question_templates=[
                "What is Metaspace in Minecraft?",
                "How does the Java Garbage Collector work?",
                "Why does Minecraft use so much native memory?",
            ],
            source_urls=[
                "https://docs.oracle.com/en/java/javase/17/gctuning/",
                "https://minecraft.wiki/w/Java",
            ],
            start_pages=["/w/Java"],
        ),
    ],
)

# --- CATEGORY 3: Minecraft Performance ---
PERFORMANCE = ResearchCategory(
    name="Minecraft Performance",
    priority="high",
    refresh="weekly",
    description="Client and server optimization, FPS, lag, memory, and render settings.",
    topics=[
        ResearchTopic(
            name="Client Optimization",
            description="How to increase FPS, reduce stuttering, and optimize settings",
            keywords=[
                "fps", "frames per second", "stuttering", "lag spikes", "render distance",
                "simulation distance", "chunk loading", "entity distance", "particles",
                "smooth lighting", "v-sync", "fullscreen", "gui scale", "mipmap levels",
                "biome blend", "clouds", "shadows", "entity shadows", "sodium", "lithium",
                "phosphor", "starlight", "ferritecore", "modernfix", "moreculling",
                "entityculling", "lazydfu", "krypton", "dynamic fps", "fps reducer",
                "texfix", "optifine", "iris", "oculus", "rubidium", "embeddium",
            ],
            question_templates=[
                "How to increase FPS in Minecraft?",
                "Which mods improve Minecraft performance?",
                "Render distance vs Simulation distance?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/Performance",
                "https://fabricmc.net/wiki/tutorial:performance",
            ],
            start_pages=["/w/Tutorials/Performance", "/w/Tutorials/Lag", "/wiki/tutorial:performance"],
        ),
        ResearchTopic(
            name="Server Optimization",
            description="Tuning Paper, Spigot, Bukkit, and server.properties",
            keywords=[
                "paper", "spigot", "bukkit", "purpur", "server.properties", "bukkit.yml",
                "spigot.yml", "paper.yml", "purpur.yml", "view-distance", "simulation-distance",
                "tick-distance", "entity-broadcast-range-percentage", "max-tick-time",
                "network-compression-threshold", "sync-chunk-writes", "max-world-size",
                "spawn-protection", "op-permission-level", "function-permission-level",
                "previews-chat", "initial-disabled-packs", "initial-enabled-packs",
                "gamerule", "randomTickSpeed", "mobGriefing", "doEntityDrops", "maxEntityCramming",
            ],
            question_templates=[
                "How to reduce lag on my Minecraft server?",
                "Best PaperMC settings?",
                "What is simulation-distance?",
            ],
            source_urls=[
                "https://docs.papermc.io/paper/admin",
                "https://minecraft.wiki/w/Server.properties",
                "https://minecraft.wiki/w/Commands/gamerule",
            ],
            start_pages=["/w/Server.properties", "/w/Commands/gamerule", "/w/Tutorials/Performance"],
        ),
        ResearchTopic(
            name="Memory & Lag",
            description="Memory leaks, hopper lag, redstone lag, entity lag, and profiling",
            keywords=[
                "memory leak", "hopper lag", "redstone lag", "entity lag", "mob cap",
                "pathfinding", "lighting engine", "block updates", "async chunk loading",
                "region file", "anvil", "mca", "compression", "thread pool", "spark",
                "tick profiler", "mspt", "tps", "lag", "freeze", "world gen lag",
            ],
            question_templates=[
                "Why is my Minecraft world lagging?",
                "How to find lag sources with Spark?",
                "What causes hopper lag?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/Lag",
                "https://spark.lucko.me/docs/",
            ],
            start_pages=["/w/Tutorials/Lag", "/w/Tutorials/Performance"],
        ),
    ],
)


# --- CATEGORY 4: Modding ---
MODDING = ResearchCategory(
    name="Modding",
    priority="high",
    refresh="weekly",
    description="Mod loaders, APIs, mod development, and popular mod ecosystems.",
    topics=[
        ResearchTopic(
            name="Mod Loaders",
            description="Differences, versions, and compatibility of Fabric, Forge, NeoForge, Quilt",
            keywords=[
                "fabric", "forge", "neoforge", "quilt", "mod loader", "fabric loader",
                "forge loader", "fabric api", "forge api", "neoforge api", "quilt api",
                "fabric versions", "forge versions", "minecraft mod loader", "loader version",
                "mod menu", "cloth config", "yacl", "owo lib", "architectury",
            ],
            question_templates=[
                "What is the difference between Fabric and Forge?",
                "Can I use NeoForge mods on Forge?",
                "Which mod loader is best for Minecraft {version}?",
            ],
            source_urls=[
                "https://fabricmc.net/wiki/",
                "https://docs.minecraftforge.net/",
                "https://neoforged.net/",
                "https://quiltmc.org/",
            ],
            start_pages=[
                "/wiki/start",
                "/wiki/tutorial:install",
                "/wiki/tutorial:mods",
                "/wiki/tutorial:optifine_alternatives",
            ],
        ),
        ResearchTopic(
            name="Mod Development",
            description="How Minecraft mods are built, Mixins, events, registries, and build tools",
            keywords=[
                "mod development", "mixin", "mixin json", "fabric api", "event bus",
                "registry", "item registry", "block registry", "entity registry", "networking",
                "gradle", "loom", "fabric loom", "forge gradle", "mappings", "yarn",
                "mojang mappings", "official mappings", "intermediary", "srg", "tiny mappings",
                "datagen", "resource pack", "model json", "blockstate json", "recipe json",
                "advancement json", "loot table json", "tag json",
            ],
            question_templates=[
                "How to create a simple Fabric mod?",
                "What is a Mixin in Minecraft modding?",
                "How do registries work in NeoForge?",
            ],
            source_urls=[
                "https://fabricmc.net/wiki/",
                "https://docs.minecraftforge.net/en/latest/",
                "https://wiki.fabricmc.net/",
            ],
            start_pages=[
                "/wiki/tutorial:setup",
                "/wiki/tutorial:programming_concepts",
                "/wiki/tutorial:registry",
            ],
        ),
        ResearchTopic(
            name="Popular Mods",
            description="Widely used mods and their functionality, compatibility, and alternatives",
            keywords=[
                "sodium", "iris", "lithium", "phosphor", "starlight", "optifine", "optifabric",
                "rubidium", "oculus", "embeddium", "modernfix", "ferritecore", "moreculling",
                "entityculling", "lazydfu", "krypton", "dynamic fps", "fps reducer",
                "jei", "rei", "emi", "journey map", "xaeros minimap", "xaeros world map",
                "wthit", "jade", "hwyla", "appleskin", "mouse tweaks", "inventory profiles next",
                "mod menu", "cloth config", "controlling", "roughly enough resources",
                "auto config", "tweakeroo", "minihud", "litematica", "malilib", "carpet mod",
                "world edit", "fastutil", "spark", "luckperms", "essential", "plasmo voice",
                "simple voice chat", "create mod", "tinkers construct", "botania", "thermal series",
            ],
            question_templates=[
                "What is the best minimap mod for Fabric?",
                "Alternatives to OptiFine for Minecraft {version}?",
                "Which performance mods work with NeoForge?",
            ],
            source_urls=[
                "https://modrinth.com/",
                "https://www.curseforge.com/minecraft/mc-mods",
                "https://fabricmc.net/wiki/tutorial:mods",
            ],
            start_pages=[
                "/wiki/tutorial:mods",
                "/wiki/tutorial:optifine_alternatives",
                "/wiki/tutorial:performance",
            ],
        ),
    ],
)

# --- CATEGORY 5: Launcher Technology ---
LAUNCHER_TECH = ResearchCategory(
    name="Launcher Technology",
    priority="medium",
    refresh="monthly",
    description="How Minecraft launchers work, instances, versions, downloads, authentication.",
    topics=[
        ResearchTopic(
            name="Launcher Internals",
            description="Instances, version JSON, assets, libraries, manifests, downloads, auth",
            keywords=[
                "launcher", "instance", "version json", "assets", "libraries", "natives",
                "manifest", "version manifest", "download pipeline", "authentication",
                "microsoft login", "minecraft account", "access token", "refresh token",
                "uuid", "profile", "skin", "multiplayer", "realms", "launch arguments",
                "classpath", "main class", "game directory", "jvm arguments", "profile json",
                "multimc", "prism launcher", "atlauncher", "gdlauncher", "curseforge app",
                "modrinth app", "technic launcher", "legacy launcher", "minecraft launcher",
            ],
            question_templates=[
                "How does a Minecraft launcher work?",
                "What is the version manifest?",
                "How does Microsoft authentication work for Minecraft?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Launcher",
                "https://wiki.prismlauncher.org/",
                "https://github.com/MultiMC/Launcher/wiki",
            ],
            start_pages=["/w/Launcher", "/w/Tutorials/Setting_up_a_server"],
        ),
        ResearchTopic(
            name="BuildMC Launcher",
            description="Specifics of the BuildMC Launcher that BuildMC AI should support",
            keywords=[
                "buildmc launcher", "buildmc ai", "buildmc instance", "buildmc profile",
                "buildmc settings", "buildmc modpack", "buildmc server", "buildmc update",
            ],
            question_templates=[
                "How do I create an instance in BuildMC Launcher?",
                "How does BuildMC AI integrate with the launcher?",
            ],
            source_urls=[
                "https://github.com/jonag-code/buildmc-launcher",
            ],
            start_pages=[],
        ),
    ],
)

# --- CATEGORY 6: Server & Multiplayer ---
SERVER_MULTIPLAYER = ResearchCategory(
    name="Server & Multiplayer",
    priority="medium",
    refresh="weekly",
    description="Server software, plugins, proxies, networking, administration, and security.",
    topics=[
        ResearchTopic(
            name="Server Software",
            description="Paper, Spigot, Bukkit, Purpur, Velocity, BungeeCord, Forge servers",
            keywords=[
                "paper", "spigot", "bukkit", "purpur", "folia", "velocity", "bungeecord",
                "waterfall", "forge server", "fabric server", "neoforge server", "quilt server",
                "server jar", "server setup", "server.properties", "bukkit.yml", "spigot.yml",
                "paper.yml", "purpur.yml", "eula", "ops.json", "whitelist.json", "usercache.json",
                "banned-players.json", "banned-ips.json", "commands.yml", "help.yml",
            ],
            question_templates=[
                "Paper vs Spigot vs Bukkit?",
                "How to set up a Velocity proxy?",
                "Which Minecraft server software is best?",
            ],
            source_urls=[
                "https://docs.papermc.io/",
                "https://docs.papermc.io/velocity",
                "https://www.spigotmc.org/wiki/",
            ],
            start_pages=["/w/Server", "/w/Tutorials/Setting_up_a_server", "/w/Server.properties"],
        ),
        ResearchTopic(
            name="Plugins & Commands",
            description="Popular plugins, permission systems, commands, and server management",
            keywords=[
                "plugins", "bukkit plugin", "spigot plugin", "paper plugin", "luckperms",
                "essentialsx", "worldguard", "worldedit", "vault", "coreprotect", "dynmap",
                "floodgate", "geyser", "viaversion", "viabackwards", "via rewind", "protocollib",
                "command", "permission", "group", "op", "console", "rcon", "query", "whitelist",
                "ban", "kick", "mute", "pvp", "economy", "shop", "warp", "home", "tpa",
            ],
            question_templates=[
                "Best plugins for a Minecraft server?",
                "How to set up LuckPerms?",
                "What is Geyser and Floodgate?",
            ],
            source_urls=[
                "https://www.spigotmc.org/resources/",
                "https://hangar.papermc.io/",
                "https://bukkit.fandom.com/wiki/",
            ],
            start_pages=["/w/Commands", "/w/Server", "/w/Tutorials/Setting_up_a_server"],
        ),
    ],
)

# --- CATEGORY 7: Redstone & Commands ---
REDSTONE_COMMANDS = ResearchCategory(
    name="Redstone & Commands",
    priority="medium",
    refresh="monthly",
    description="Vanilla mechanics, redstone engineering, commands, datapacks, and functions.",
    topics=[
        ResearchTopic(
            name="Redstone",
            description="Redstone components, circuits, farms, and mechanics",
            keywords=[
                "redstone", "redstone dust", "redstone torch", "repeater", "comparator",
                "observer", "piston", "sticky piston", "slime block", "honey block", "hopper",
                "dropper", "dispenser", "dropper elevator", "item elevator", "zero tick",
                "one tick", "bud", "block update detector", "observer clock", "redstone clock",
                "auto sorter", "super smelter", "mob farm", "iron farm", "villager breeder",
                "sugarcane farm", "cactus farm", "bamboo farm", "kelp farm", "mob switch",
            ],
            question_templates=[
                "How to build a zero-tick farm?",
                "What does an Observer do?",
                "How to make an item sorter?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Redstone",
                "https://minecraft.wiki/w/Redstone_circuits",
                "https://minecraft.wiki/w/Tutorials/Redstone",
            ],
            start_pages=["/w/Redstone", "/w/Redstone_circuits", "/w/Tutorials/Redstone"],
        ),
        ResearchTopic(
            name="Commands & Datapacks",
            description="Minecraft commands, functions, datapacks, predicates, advancements, loot tables",
            keywords=[
                "commands", "command block", "function", "datapack", "mcfunction", "selector",
                "execute", "scoreboard", "tag", "data", "nbt", "target selector", "tellraw",
                "summon", "setblock", "fill", "clone", "scoreboard objectives", "teams",
                "advancement", "predicate", "loot table", "recipe", "dimension", "structure",
                "resource pack", "data pack", "worldgen json", "biome json", "configured feature",
            ],
            question_templates=[
                "How to write a datapack?",
                "What is the execute command syntax?",
                "How to create a custom advancement?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Commands",
                "https://minecraft.wiki/w/Data_pack",
                "https://minecraft.wiki/w/Function",
            ],
            start_pages=["/w/Commands", "/w/Data_pack", "/w/Function", "/w/Tutorials/Creating_a_data_pack"],
        ),
    ],
)

# --- CATEGORY 8: OS & Hardware ---
OS_HARDWARE = ResearchCategory(
    name="Operating Systems & Hardware",
    priority="medium",
    refresh="monthly",
    description="Linux, Windows, GPU drivers, Java setup, and hardware tuning for Minecraft.",
    topics=[
        ResearchTopic(
            name="Linux for Minecraft",
            description="Linux distributions, drivers, Proton, Wine, GameMode, and ROCm",
            keywords=[
                "linux", "ubuntu", "linux mint", "arch", "debian", "fedora", "proton", "wine",
                "lutris", "heroic", "gamemode", "feral gamemode", "mangohud", "mesa",
                "rocm", "cuda", "vulkan", "opengl", "amd gpu", "nvidia gpu", "intel gpu",
                "nvidia driver", "amd driver", "mesa driver", "kernel driver", "wayland", "x11",
                "flatpak", "appimage", "snap", "apt", "pacman", "dnf", "systemd", "journalctl",
            ],
            question_templates=[
                "How to install Minecraft on Linux?",
                "How to set up ROCm for PyTorch?",
                "Which Linux distro is best for gaming?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/Updating_video_card_drivers",
                "https://rocm.docs.amd.com/",
                "https://docs.mesa3d.org/",
            ],
            start_pages=["/w/Tutorials/Updating_video_card_drivers", "/w/Tutorials/Linux"],
        ),
        ResearchTopic(
            name="GPU & Drivers",
            description="GPU architectures, driver versions, and graphics APIs for Minecraft",
            keywords=[
                "gpu", "vram", "opengl", "vulkan", "directx", "shader", "driver", "rocm",
                "cuda", "mesa", "nvidia", "amd", "intel", "iris", "optifine", "oculus",
                "sodium", "embeddium", "rubidium", "graphics settings", "render pipeline",
                "compatibility mode", "angle", "zink", "gallium", "rdna", "rdna2", "rdna3",
            ],
            question_templates=[
                "Which GPU driver is best for Minecraft?",
                "How much VRAM does Minecraft need?",
                "OpenGL vs Vulkan for Minecraft?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/Updating_video_card_drivers",
                "https://www.amd.com/en/support",
                "https://www.nvidia.com/Download/index.aspx",
            ],
            start_pages=["/w/Tutorials/Updating_video_card_drivers"],
        ),
    ],
)

# --- CATEGORY 9: AI Support & Diagnostics ---
AI_SUPPORT = ResearchCategory(
    name="AI Support & Diagnostics",
    priority="high",
    refresh="weekly",
    description="How BuildMC AI can help users: log analysis, recommendations, configuration, troubleshooting.",
    topics=[
        ResearchTopic(
            name="Automated Troubleshooting",
            description="Diagnose common Minecraft problems from logs and settings",
            keywords=[
                "troubleshooting", "diagnose", "log analysis", "crash log", "latest.log",
                "mod conflict", "performance issue", "lag", "freeze", "black screen",
                "white screen", "not launching", "login error", "connection error",
                "authentication failed", "microsoft account", "skin not loading",
                "sound not working", "controller not working", "mouse lag", "keyboard not working",
            ],
            question_templates=[
                "Minecraft is not launching, what should I do?",
                "Why is my game freezing?",
                "How to fix login error?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/How_to_read_a_crash_report",
                "https://help.minecraft.net/hc/en-us",
            ],
            start_pages=["/w/Tutorials/How_to_read_a_crash_report", "/w/Tutorials/Recover_corrupted_saved_world_data"],
        ),
        ResearchTopic(
            name="Configuration Recommendations",
            description="Suggest optimal settings, mods, JVM args, and launcher configs",
            keywords=[
                "recommendation", "optimal settings", "best mods", "jvm args", "render distance",
                "simulation distance", "ram allocation", "modpack", "performance settings",
                "server settings", "launcher settings", "java version", "shader settings",
                "resource pack", "control settings", "keybinds",
            ],
            question_templates=[
                "What are the best settings for my PC?",
                "Which mods should I install for performance?",
                "How much RAM should I allocate?",
            ],
            source_urls=[
                "https://minecraft.wiki/w/Tutorials/Performance",
                "https://fabricmc.net/wiki/tutorial:performance",
            ],
            start_pages=["/w/Tutorials/Performance", "/w/Tutorials/Lag", "/wiki/tutorial:performance"],
        ),
    ],
)


# --- CATEGORY 10: Modpacks & Versioning ---
MODPACKS = ResearchCategory(
    name="Modpacks & Versioning",
    priority="medium",
    refresh="weekly",
    description="Modpack ecosystems, CurseForge, Modrinth, packwiz, version pinning, and updates.",
    topics=[
        ResearchTopic(
            name="Modpack Platforms",
            description="CurseForge, Modrinth, Technic, ATLauncher, FTB, and their ecosystems",
            keywords=[
                "modpack", "curseforge", "modrinth", "technic", "ftb", "atlauncher", "modrinth pack",
                "curseforge app", "modrinth app", "curseforge api", "modrinth api", "modpack index",
                "modpack manifest", "minecraftinstance.json", "modpack.json", "packwiz",
            ],
            question_templates=[
                "How to install a modpack from CurseForge?",
                "What is the best Minecraft modpack launcher?",
                "How to create a modpack?",
            ],
            source_urls=[
                "https://www.curseforge.com/minecraft/modpacks",
                "https://modrinth.com/modpacks",
                "https://docs.modrinth.com/",
            ],
            start_pages=[
                "/w/Tutorials/Installing_modpacks",
                "/w/Tutorials/Creating_modpacks",
            ],
        ),
        ResearchTopic(
            name="Packwiz & Mod Versioning",
            description="Declarative modpack management with packwiz and version pinning",
            keywords=[
                "packwiz", "packwiz bootstrap", "packwiz install", "packwiz refresh",
                "mod version pinning", "semantic versioning", "mod version", "minecraft version",
                "mod loader version", "dependency resolution", "mod update", "mod downgrade",
                "mrpack", "curseforge pack", "zip modpack", "export modpack", "import modpack",
            ],
            question_templates=[
                "How to use packwiz for a modpack?",
                "How to pin mod versions in a pack?",
                "What is an mrpack file?",
            ],
            source_urls=[
                "https://packwiz.infra.link/",
                "https://modrinth.com/",
                "https://www.curseforge.com/",
            ],
            start_pages=[
                "https://packwiz.infra.link/",
                "https://docs.modrinth.com/docs/modpacks/",
            ],
        ),
    ],
)


def get_catalog() -> List[ResearchCategory]:
    return [
        ERROR_DIAGNOSIS,
        JAVA_JVM,
        PERFORMANCE,
        MODDING,
        MODPACKS,
        LAUNCHER_TECH,
        SERVER_MULTIPLAYER,
        REDSTONE_COMMANDS,
        OS_HARDWARE,
        AI_SUPPORT,
    ]


def export_catalog(path: Path):
    catalog = [asdict(c) for c in get_catalog()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[catalog] exported {len(catalog)} categories to {path}")


if __name__ == "__main__":
    export_catalog(Path("data/research_catalog.json"))
