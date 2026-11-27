"use client";

import { useEffect, useState } from "react";
import {
  Broadcast,
  ChartBar,
  ChatCircleDots,
  Database,
  Flask,
  Heartbeat,
  List,
  NotePencil,
  SidebarSimple,
  Trash,
  X,
} from "@phosphor-icons/react";
import { BenchmarkTab } from "@/components/BenchmarkTab";
import { BrandMark } from "@/components/BrandMark";
import { ChatWorkspace, type AnalysisSession } from "@/components/ChatWorkspace";
import { EdaInsightsTab } from "@/components/EdaInsightsTab";
import { RetrainTab } from "@/components/RetrainTab";
import { apiUrl, health, type Health } from "@/lib/api";

const views = [
  { id: "assistant", title: "ECG Assistant", icon: ChatCircleDots, subtitle: "" },
  {
    id: "dataset",
    title: "Dataset",
    icon: Database,
    subtitle: "MIT-BIH Arrhythmia overview, class balance, and exploratory figures.",
  },
  {
    id: "benchmark",
    title: "Benchmarks",
    icon: ChartBar,
    subtitle: "Model comparison, CPU latency, and confusion matrices across all six models.",
  },
  {
    id: "retrain",
    title: "Retraining",
    icon: Flask,
    subtitle: "Fine-tune the model locally with custom labeled ECG beats.",
  },
] as const;

type ViewId = (typeof views)[number]["id"];

export default function Home() {
  const [selected, setSelected] = useState<ViewId>("assistant");
  const [service, setService] = useState<Health>();
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [sessions, setSessions] = useState<AnalysisSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  useEffect(() => {
    if (apiUrl) void health().then(setService).catch(() => {});
  }, []);

  const currentView = views.find((v) => v.id === selected)!;
  const CurrentIcon = currentView.icon;

  function handleAddSession(session: AnalysisSession) {
    setSessions((prev) => [session, ...prev]);
    setActiveSessionId(session.id);
    setSelected("assistant");
  }

  function handleNewAnalysis() {
    setActiveSessionId(null);
    setSelected("assistant");
    setMobileOpen(false);
  }

  function selectSession(id: string) {
    setActiveSessionId(id);
    setSelected("assistant");
    setMobileOpen(false);
  }

  function selectView(id: ViewId) {
    setSelected(id);
    setMobileOpen(false);
  }

  function deleteSession(id: string) {
    setSessions((prev) => {
      const next = prev.filter((item) => item.id !== id);
      if (activeSessionId === id) {
        setActiveSessionId(next[0]?.id ?? null);
      }
      return next;
    });
  }

  function clearSessions() {
    setSessions([]);
    setActiveSessionId(null);
  }

  return (
    <div className={`app-shell ${sidebarOpen ? "sidebar-open" : "sidebar-closed"}`}>
      {mobileOpen && (
        <div
          className="mobile-backdrop"
          aria-hidden="true"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <aside
        className={`sidebar ${mobileOpen ? "mobile-open" : ""}`}
        aria-label="Workspace navigation"
      >
        <div className="sidebar-top">
          <button
            type="button"
            className="brand-btn"
            onClick={handleNewAnalysis}
            aria-label="CardioTrace home"
          >
            <span className="brand-badge">
              <BrandMark size={20} />
            </span>
            {sidebarOpen && (
              <span className="brand-word title-3">
                Cardio<span>Trace</span>
              </span>
            )}
          </button>

          <button
            type="button"
            className="icon-btn desktop-toggle"
            onClick={() => setSidebarOpen((open) => !open)}
            aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
            title={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
          >
            <SidebarSimple size={18} />
          </button>

          <button
            type="button"
            className="icon-btn mobile-close"
            onClick={() => setMobileOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <button
          type="button"
          className="new-chat-btn button-sm"
          onClick={handleNewAnalysis}
        >
          <NotePencil size={17} />
          {sidebarOpen && <span>New analysis</span>}
        </button>

        <nav className="sidebar-nav" aria-label="Views">
          {views.map(({ id, title, icon: Icon }) => (
            <button
              key={id}
              type="button"
              aria-current={selected === id ? "page" : undefined}
              className={`nav-item button-sm ${selected === id ? "active" : ""}`}
              onClick={() => selectView(id)}
              title={title}
            >
              <Icon size={18} weight={selected === id ? "fill" : "regular"} />
              {sidebarOpen && <span>{title}</span>}
            </button>
          ))}
        </nav>

        {sidebarOpen && (
          <div className="history-section">
            <div className="history-header">
              <span className="caption-4 history-label">Recent analyses</span>
              {sessions.length > 0 && (
                <button
                  type="button"
                  className="text-button caption-5 history-clear"
                  onClick={clearSessions}
                >
                  Clear all
                </button>
              )}
            </div>
            {sessions.length === 0 ? (
              <p className="caption-5 history-empty">
                No analyses yet. Upload a CSV or ECG image to begin.
              </p>
            ) : (
              <ul className="history-list">
                {sessions.map((item) => {
                  const isActive = selected === "assistant" && activeSessionId === item.id;
                  return (
                    <li key={item.id} className={`history-row ${isActive ? "active" : ""}`}>
                      <button
                        type="button"
                        className="history-item"
                        onClick={() => selectSession(item.id)}
                      >
                        <span className="body-6 history-title">{item.title}</span>
                        <span className="caption-5 history-meta">{item.createdAt}</span>
                      </button>
                      <button
                        type="button"
                        className="history-delete"
                        aria-label={`Delete ${item.title}`}
                        title="Delete analysis"
                        onClick={() => deleteSession(item.id)}
                      >
                        <Trash size={14} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}

        <div className="sidebar-bottom">
          <div className="runtime-pill" title={service ? "FastAPI connected" : "Browser ONNX inference"}>
            <Broadcast size={16} weight="duotone" />
            {sidebarOpen && (
              <span className="caption-4">
                {service ? "API connected" : "Browser inference"}
              </span>
            )}
          </div>
        </div>
      </aside>

      <div className="workspace-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-menu-btn"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <List size={20} />
            </button>
          </div>

          <span className="signal-spec caption-4">
            <Heartbeat size={15} weight="duotone" />
            Single lead ECG · 125 Hz
          </span>
        </header>

        {selected === "assistant" ? (
          <ChatWorkspace
            service={service}
            sessions={sessions}
            activeSessionId={activeSessionId}
            onAddSession={handleAddSession}
          />
        ) : (
          <main className="lab-scroll">
            <div className="lab-frame">
              <div className="lab-head">
                <span className="lab-head-icon" aria-hidden="true">
                  <CurrentIcon size={22} weight="duotone" />
                </span>
                <div className="lab-head-text">
                  <h1 className="heading-4">{currentView.title}</h1>
                  {currentView.subtitle && (
                    <p className="body-6 lab-head-subtitle">{currentView.subtitle}</p>
                  )}
                </div>
              </div>
              {selected === "dataset" && <EdaInsightsTab />}
              {selected === "benchmark" && <BenchmarkTab />}
              {selected === "retrain" && (
                <RetrainTab
                  service={service}
                  onActivated={() => void health().then(setService).catch(() => {})}
                />
              )}
              <footer>For research and education only</footer>
            </div>
          </main>
        )}
      </div>
    </div>
  );
}
