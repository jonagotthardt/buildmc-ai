import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  Cpu,
  Globe,
  Search,
  MessageSquare,
  Brain,
  Settings,
  Library,
  HelpCircle,
  ScrollText,
  Activity,
  Bot,
  Loader2,
} from "lucide-react";
import { useAppStatus } from "../lib/AppStatusContext";

const navItems = [
  { to: "/", icon: LayoutDashboard, label: "Dashboard" },
  { to: "/activity", icon: Activity, label: "Activity" },
  { to: "/autonomous", icon: Bot, label: "Autonomous" },
  { to: "/knowledge", icon: Library, label: "Knowledge" },
  { to: "/ask-ai", icon: HelpCircle, label: "Ask AI" },
  { to: "/research", icon: Search, label: "Deep Research" },
  { to: "/crawling", icon: Globe, label: "Crawling & KB" },
  { to: "/training", icon: Cpu, label: "Training" },
  { to: "/models", icon: Brain, label: "Models" },
  { to: "/chat", icon: MessageSquare, label: "Chat" },
  { to: "/logs", icon: ScrollText, label: "Logs" },
  { to: "/settings", icon: Settings, label: "Settings" },
];

export function Layout({ children }: { children: React.ReactNode }) {
  const { reachable } = useAppStatus();
  return (
    <div className="flex h-screen bg-dark-900 text-white">
      <aside className="w-60 bg-dark-800 border-r border-dark-700 flex flex-col">
        <div className="p-4 border-b border-dark-700">
          <h1 className="text-xl font-bold text-brand-400">BuildMC AI</h1>
          <p className="text-xs text-gray-400">Desktop Control Center</p>
        </div>
        <nav className="flex-1 p-3 space-y-1">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2 rounded-lg text-sm transition-colors ${
                  isActive
                    ? "bg-brand-600 text-white"
                    : "text-gray-300 hover:bg-dark-700 hover:text-white"
                }`
              }
            >
              <item.icon size={18} />
              <span>{item.label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="p-4 text-xs text-gray-500 border-t border-dark-700">
          v0.1.0 · Windows
        </div>
      </aside>
      <main className="flex-1 overflow-auto p-6 relative">
        {!reachable && (
          <div className="absolute inset-0 z-50 bg-dark-900/90 flex flex-col items-center justify-center text-center p-6">
            <Loader2 className="animate-spin text-brand-400 mb-4" size={48} />
            <h2 className="text-xl font-semibold mb-2">Starting BuildMC AI services...</h2>
            <p className="text-gray-400 max-w-md">
              The API server and scheduler are being started in the background.
              This can take a few seconds on first launch.
            </p>
          </div>
        )}
        {children}
      </main>
    </div>
  );
}
