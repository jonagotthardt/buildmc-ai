import { Routes, Route } from "react-router-dom";
import { Layout } from "./components/Layout";
import { Dashboard } from "./pages/Dashboard";
import { Training } from "./pages/Training";
import { Crawling } from "./pages/Crawling";
import { Research } from "./pages/Research";
import { Chat } from "./pages/Chat";
import { Models } from "./pages/Models";
import { Settings } from "./pages/Settings";
import { Knowledge } from "./pages/Knowledge";
import { AskAI } from "./pages/AskAI";
import { Activity } from "./pages/Activity";
import { Autonomous } from "./pages/Autonomous";
import { Logs } from "./pages/Logs";

function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/activity" element={<Activity />} />
        <Route path="/autonomous" element={<Autonomous />} />
        <Route path="/knowledge" element={<Knowledge />} />
        <Route path="/ask-ai" element={<AskAI />} />
        <Route path="/research" element={<Research />} />
        <Route path="/crawling" element={<Crawling />} />
        <Route path="/training" element={<Training />} />
        <Route path="/models" element={<Models />} />
        <Route path="/chat" element={<Chat />} />
        <Route path="/logs" element={<Logs />} />
        <Route path="/settings" element={<Settings />} />
      </Routes>
    </Layout>
  );
}

export default App;
