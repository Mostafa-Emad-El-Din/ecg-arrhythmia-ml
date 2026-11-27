"use client";

import { useEffect, useState, type CSSProperties } from "react";
import { ArrowsDownUp, ChartBar, Gauge, Timer } from "@phosphor-icons/react";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { classCodes, getAsset, models, percent, type Benchmark, type Model } from "@/lib/ecg";

const sortable = [
  ["macroF1", "Macro-F1", percent],
  ["balancedAccuracy", "Balanced acc.", percent],
  ["sRecall", "S recall", percent],
  ["vRecall", "V recall", percent],
  ["prAuc", "PR-AUC", percent],
  ["latencyMs", "CPU (ms)", (value: number) => value.toFixed(2)],
  ["trainingSeconds", "Train (s)", (value: number) => value.toFixed(1)],
  ["sizeMb", "Size (MiB)", (value: number) => value.toFixed(2)],
  ["beatsPerSecond", "Beats/s", (value: number) => Math.round(value).toLocaleString("en")],
] as const;

type SortKey = (typeof sortable)[number][0];
type Row = Benchmark["models"][number];
function valueOf(row: Row, key: SortKey) {
  if (key === "sRecall") return row.recall[1];
  if (key === "vRecall") return row.recall[2];
  return row[key];
}

function mixRgb(from: [number, number, number], to: [number, number, number], t: number): string {
  const clamped = Math.min(1, Math.max(0, t));
  const r = Math.round(from[0] + (to[0] - from[0]) * clamped);
  const g = Math.round(from[1] + (to[1] - from[1]) * clamped);
  const b = Math.round(from[2] + (to[2] - from[2]) * clamped);
  return `rgb(${r}, ${g}, ${b})`;
}

function matrixCellStyle(count: number, rowShare: number, isDiagonal: boolean): CSSProperties {
  if (count === 0) {
    return { background: "#f7f4f3", color: "#a3a3a3", fontWeight: 400 };
  }

  if (isDiagonal) {
    if (rowShare >= 0.5) {
      return {
        background: mixRgb([184, 60, 87], [125, 28, 51], (rowShare - 0.5) / 0.5),
        color: "#ffffff",
        fontWeight: 700,
      };
    }
    const t = Math.pow(rowShare / 0.5, 0.85);
    return {
      background: mixRgb([252, 230, 235], [196, 77, 102], t),
      color: rowShare >= 0.35 ? "#ffffff" : "#231919",
      fontWeight: 600,
    };
  }

  const intensity = Math.pow(Math.min(1, Math.max(0, rowShare)), 0.6);
  return {
    background: mixRgb([252, 241, 228], [212, 104, 42], intensity),
    color: "#231919",
    fontWeight: rowShare >= 0.15 ? 600 : 400,
  };
}

export function BenchmarkTab() {
  const [data, setData] = useState<Benchmark>();
  const [error, setError] = useState("");
  const [order, setOrder] = useState<{ key: SortKey; ascending: boolean }>({ key: "macroF1", ascending: false });
  const [chosen, setChosen] = useState<Model>("hybrid");
  useEffect(() => {
    getAsset<Benchmark>("/reports/benchmark_results.json").then(setData).catch(() => setError("Couldn’t load the benchmarks. Refresh to try again."));
  }, []);

  if (error) return <div className="panel state-panel" role="alert">{error}</div>;
  if (!data) return <div className="panel state-panel">Loading benchmark results…</div>;
  const rows = data.models.toSorted((a, b) => (valueOf(a, order.key) - valueOf(b, order.key)) * (order.ascending ? 1 : -1));
  const best = data.models.reduce((leader, row) => row.macroF1 > leader.macroF1 ? row : leader);
  const fastest = data.models.reduce((leader, row) => row.latencyMs < leader.latencyMs ? row : leader);
  const selected = data.models.find((row) => row.id === chosen) || best;
  const dots = data.models.map((row) => ({ name: models[row.id], latency: row.latencyMs, score: +(row.macroF1 * 100).toFixed(2) }));

  return <>
    <div className="stat-grid stat-grid-three">
      <section className="panel stat"><ChartBar size={18} /><span>Best macro F1 · {models[best.id]}</span><strong>{percent(best.macroF1)}</strong></section>
      <section className="panel stat"><Gauge size={18} /><span>Lowest CPU latency · {models[fastest.id]}</span><strong>{fastest.latencyMs.toFixed(2)} ms</strong></section>
      <section className="panel stat"><Timer size={18} /><span>Held-out test beats</span><strong>{data.testRows.toLocaleString("en")}</strong></section>
    </div>
    <section className="panel info-panel">
      <div className="card-header"><div><h2>Model comparison</h2>
        <p>Trained on {data.training.train_rows.toLocaleString("en")} beats in the {data.training.mode} run. Deep models ran for up to {data.training.epoch_limit} epochs. SVM used {data.training.svm}.</p></div></div>
      <div className="table-scroll"><table className="benchmark-table"><thead><tr><th>Model</th>{sortable.map(([key, label]) =>
        <th key={key} aria-sort={order.key === key ? order.ascending ? "ascending" : "descending" : undefined}>
          <button type="button" onClick={() => setOrder({ key, ascending: order.key === key ? !order.ascending : key === "latencyMs" })}>
            {label}<ArrowsDownUp size={12} />
          </button>
        </th>)}</tr></thead>
        <tbody>{rows.map((row) => <tr key={row.id}><td>{models[row.id]}</td>
          {sortable.map(([key, , format]) => <td key={key} className={order.key === key ? "emphasis" : ""}>{format(valueOf(row, key))}</td>)}</tr>)}</tbody>
      </table></div>
    </section>
    <div className="fig-grid">
      <section className="panel info-panel">
        <div className="card-header"><h2>Macro-F1 vs. CPU time per beat</h2></div>
        <div className="scatter"><ResponsiveContainer width="100%" height={270}><ScatterChart margin={{ top: 10, bottom: 24, right: 15, left: 5 }}>
          <CartesianGrid stroke="#e4d5d0" />
          <XAxis type="number" dataKey="latency" name="CPU latency" unit=" ms" domain={[0, "auto"]} stroke="#6b5858"
            label={{ value: "CPU latency (ms)", position: "bottom", fill: "#6b5858" }} />
          <YAxis type="number" dataKey="score" name="Macro F1" unit="%" domain={[0, 100]} stroke="#6b5858" />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} content={({ active, payload }) => {
            const point = payload?.[0]?.payload as (typeof dots)[number] | undefined;
            return active && point ? <div className="chart-tooltip"><strong>{point.name}</strong><span>{point.score}% macro F1 · {point.latency.toFixed(2)} ms</span></div> : null;
          }} />
          <Scatter data={dots} fill="#c44d66" />
        </ScatterChart></ResponsiveContainer></div>
      </section>
      <section className="panel info-panel">
        <div className="card-header"><div><h2>Confusion matrix</h2><p>Color intensity reflects the share of each actual class.</p></div>
          <select aria-label="Select benchmark model" value={chosen} onChange={(event) => setChosen(event.target.value as Model)}>
            {Object.entries(models).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </div>
        <table className="matrix">
          <thead><tr><th scope="col">Actual</th>{classCodes.map((code) => <th scope="col" key={code}>{code}</th>)}</tr></thead>
          <tbody>{selected.confusion.map((row, r) => {
            const rowTotal = Math.max(row.reduce((sum, cell) => sum + cell, 0), 1);
            return <tr key={r}><th scope="row">{classCodes[r]}</th>{row.map((count, c) => {
              const rowShare = count / rowTotal;
              return <td key={c} title={percent(rowShare)} style={matrixCellStyle(count, rowShare, r === c)}>{count.toLocaleString("en")}</td>;
            })}</tr>;
          })}</tbody>
        </table>
        <div className="matrix-footer">
          <p className="matrix-note">Rows show actual classes. Columns show predictions.</p>
          <div className="matrix-legend" aria-label="Matrix color legend">
            <span className="matrix-legend-item"><i className="matrix-swatch matrix-swatch-correct" aria-hidden="true" />Correct</span>
            <span className="matrix-legend-item"><i className="matrix-swatch matrix-swatch-error" aria-hidden="true" />Misclassified</span>
            <span className="matrix-legend-item"><i className="matrix-swatch matrix-swatch-zero" aria-hidden="true" />Zero</span>
          </div>
        </div>
      </section>
      <section className="panel info-panel">
        <div className="card-header"><div><h2>Performance with added noise</h2><p>Macro-F1 after adding Gaussian noise.</p></div></div>
        <div className="table-scroll"><table><thead><tr><th>Model</th><th>Clean</th><th>20 dB</th><th>15 dB</th><th>10 dB</th></tr></thead>
          <tbody>{data.models.map((row) => <tr key={row.id}><td>{models[row.id]}</td><td>{percent(row.macroF1)}</td>
            {["20", "15", "10"].map((db) => <td key={db}>{percent(row.noise[db])}</td>)}</tr>)}</tbody>
        </table></div>
      </section>
      <section className="panel info-panel">
        <div className="card-header"><div><h2>PTB transfer</h2><p>Binary classification on PTB with the hybrid encoder frozen.</p></div></div>
        {data.ptbTransfer ? <div className="mini-stats">
          <div><span>ROC-AUC</span><strong>{percent(data.ptbTransfer.rocAuc)}</strong></div>
          <div><span>Binary F1</span><strong>{percent(data.ptbTransfer.f1)}</strong></div>
          <div><span>Test beats</span><strong>{data.ptbTransfer.testRows.toLocaleString("en")}</strong></div>
        </div> : <p className="state-panel">PTB results are unavailable.</p>}
        <div className="card-header compact"><div><h2>Class imbalance</h2><p>Random Forest scores on the validation set.</p></div></div>
        <div className="table-scroll"><table><thead><tr><th>Method</th><th>Macro-F1</th><th>S recall</th><th>F recall</th></tr></thead>
          <tbody>{data.imbalance.map((row) => <tr key={row.method}><td>{row.method}</td><td>{percent(row.macroF1)}</td><td>{percent(row.sRecall)}</td><td>{percent(row.fRecall)}</td></tr>)}</tbody>
        </table></div>
      </section>
    </div>
  </>;
}
