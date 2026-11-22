"use client";

import { useEffect, useState } from "react";
import { Activity, BarChart3, Database, FlaskConical, Radio } from "lucide-react";
import { LiveAnalyzerTab } from "@/components/LiveAnalyzerTab";
import { EdaInsightsTab } from "@/components/EdaInsightsTab";
import { BenchmarkTab } from "@/components/BenchmarkTab";
import { RetrainTab } from "@/components/RetrainTab";
import { apiUrl, health, type Health } from "@/lib/api";

const tabs = [
  { id: "analyzer", title: "Live analyzer", icon: Activity, subtitle: "Inspect a heartbeat waveform and classify it into one of five AAMI beat categories." },
  { id: "dataset", title: "Dataset insights", icon: Database, subtitle: "Explore heartbeat distributions, signal morphology, and engineered features." },
  { id: "benchmark", title: "Model benchmark", icon: BarChart3, subtitle: "Compare classification performance, CPU latency, and robustness across six models." },
  { id: "retrain", title: "Retraining", icon: FlaskConical, subtitle: "Fine-tune a checkpoint and compare its performance on a reserved validation set." },
] as const;

export default function Home() {
  const [selected, setSelected] = useState<(typeof tabs)[number]["id"]>("analyzer");
  const [service, setService] = useState<Health>();
  useEffect(() => {
    if (apiUrl) void health().then(setService).catch(() => {});
  }, []);
  const tab = tabs.find(({ id }) => id === selected)!;

  return <div className="shell">
    <header className="masthead">
      <div className="topbar frame">
        <a className="brand" href="/" aria-label="CardioTrace home">
          <span className="brand-icon"><Activity size={23} strokeWidth={2.5} /></span>
          <span><strong>Cardio<span>Trace</span></strong><small>ECG RESEARCH LAB</small></span>
        </a>
        <span className="runtime-status"><Radio size={15} />{service ? "API connected" : "Browser inference"}</span>
      </div>
      <nav className="frame tabs" aria-label="Dashboard">
        {tabs.map(({ id, title, icon: Icon }) => <button type="button" key={id} aria-current={selected === id ? "page" : undefined}
          className={selected === id ? "active-tab" : ""} onClick={() => setSelected(id)}><Icon size={17} />{title}</button>)}
      </nav>
    </header>
    <main className="frame main">
      <div className="page-head">
        <div><h1>{tab.title}</h1><p>{tab.subtitle}</p></div>
        {selected === "analyzer" && <span className="signal-spec"><Activity size={16} /> Single-lead ECG <span /> 125 Hz</span>}
      </div>
      <div hidden={selected !== "analyzer"}><LiveAnalyzerTab service={service} /></div>
      {selected === "dataset" && <EdaInsightsTab />}
      {selected === "benchmark" && <BenchmarkTab />}
      {selected === "retrain" && <RetrainTab service={service} onActivated={() => void health().then(setService).catch(() => {})} />}
      <footer><span>CardioTrace · Machine learning coursework</span><span>For research and education only</span></footer>
    </main>
  </div>;
}
