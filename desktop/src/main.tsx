import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { AppStatusProvider } from "./lib/AppStatusContext";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <BrowserRouter>
      <AppStatusProvider>
        <App />
      </AppStatusProvider>
    </BrowserRouter>
  </React.StrictMode>,
);
