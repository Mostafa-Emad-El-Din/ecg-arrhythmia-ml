"use client";

import { useEffect, useState } from "react";
import { ArrowDownUp, BarChart3, Gauge, Timer } from "lucide-react";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { classCodes, errorMessage, getAsset, models, percent, type Benchmark, type Model } from "@/lib/ecg";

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

export function BenchmarkTab() {
  const [data, setData] = useState<Benchmark>();
  const [error, setError] = useState("");
  const [order, setOrder] = useState<{ key: SortKey; ascending: boolean }>({ key: "macroF1", ascending: false });
  const [chosen, setChosen] = useState<Model>("hybrid");
  useEffect(() => {
    getAsset<Benchmark>("/reports/benchmark_results.json").then(setData).catch((reason) => setError(errorMessage(reason)));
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
      <section className="panel stat"><BarChart3 size={18} /><span>Best macro-F1 · {models[best.id]}</span><strong>{percent(best.macroF1)}</strong></section>
      <section className="panel stat"><Gauge size={18} /><span>Fastest CPU · {models[fastest.id]}</span><strong>{fastest.latencyMs.toFixed(2)} ms</strong></section>
      <section className="panel stat"><Timer size={18} /><span>Held-out test beats</span><strong>{data.testRows.toLocaleString("en")}</strong></section>
    </div>
    <section className="panel info-panel">
      <div className="card-header"><div><h2>Model comparison</h2>
        <p>{data.training.train_rows.toLocaleString("en")} training beats · {data.training.mode} run · up to {data.training.epoch_limit} deep learning epochs · SVM uses {data.training.svm}</p></div></div>
      <div className="table-scroll"><table className="benchmark-table"><thead><tr><th>Model</th>{sortable.map(([key, label]) =>
        <th key={key} aria-sort={order.key === key ? order.ascending ? "ascending" : "descending" : undefined}>
          <button type="button" onClick={() => setOrder({ key, ascending: order.key === key ? !order.ascending : key === "latencyMs" })}>
            {label}<ArrowDownUp size={12} />
          </button>
        </th>)}</tr></thead>
        <tbody>{rows.map((row) => <tr key={row.id}><td>{models[row.id]}</td>
          {sortable.map(([key, , format]) => <td key={key} className={order.key === key ? "emphasis" : ""}>{format(valueOf(row, key))}</td>)}</tr>)}</tbody>
      </table></div>
    </section>
    <div className="fig-grid">
      <section className="panel info-panel">
        <div className="card-header"><div><h2>Performance vs. latency</h2><p>Macro-F1 on the held-out set and mean CPU time per beat.</p></div></div>
        <div className="scatter"><ResponsiveContainer width="100%" height={270}><ScatterChart margin={{ top: 10, bottom: 24, right: 15, left: 5 }}>
          <CartesianGrid stroke="#2c3648" />
          <XAxis type="number" dataKey="latency" name="CPU latency" unit=" ms" domain={[0, "auto"]} stroke="#9baac0"
            label={{ value: "CPU latency (ms)", position: "bottom", fill: "#9baac0" }} />
          <YAxis type="number" dataKey="score" name="Macro-F1" unit="%" domain={[0, 100]} stroke="#9baac0" />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} content={({ active, payload }) => {
            const point = payload?.[0]?.payload as (typeof dots)[number] | undefined;
            return active && point ? <div className="chart-tooltip"><strong>{point.name}</strong><span>{point.score}% macro-F1 · {point.latency.toFixed(2)} ms</span></div> : null;
          }} />
          <Scatter data={dots} fill="#55dec0" />
        </ScatterChart></ResponsiveContainer></div>
      </section>
      <section className="panel info-panel">
        <div className="card-header"><div><h2>Confusion matrix</h2><p>Counts shaded by the share of each actual class.</p></div>
          <select aria-label="Select benchmark model" value={chosen} onChange={(event) => setChosen(event.target.value as Model)}>
            {Object.entries(models).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </div>
        <table className="matrix"><caption>Rows are actual classes · columns are predictions</caption>
          <thead><tr><th scope="col">Actual</th>{classCodes.map((code) => <th scope="col" key={code}>{code}</th>)}</tr></thead>
          <tbody>{selected.confusion.map((row, r) => <tr key={r}><th scope="row">{classCodes[r]}</th>{row.map((count, c) => {
            const fraction = count / Math.max(row.reduce((sum, cell) => sum + cell, 0), 1);
            return <td key={c} title={percent(fraction)} style={{ background: "rgba(85, 222, 192," + (0.05 + fraction * 0.38) + ")" }}>{count.toLocaleString("en")}</td>;
          })}</tr>)}</tbody>
        </table>
      </section>
      <section className="panel info-panel">
        <div className="card-header"><div><h2>Noise robustness</h2><p>Macro-F1 after adding Gaussian noise at three signal-to-noise ratios.</p></div></div>
        <div className="table-scroll"><table><thead><tr><th>Model</th><th>Clean</th><th>20 dB</th><th>15 dB</th><th>10 dB</th></tr></thead>
          <tbody>{data.models.map((row) => <tr key={row.id}><td>{models[row.id]}</td><td>{percent(row.macroF1)}</td>
            {["20", "15", "10"].map((db) => <td key={db}>{percent(row.noise[db])}</td>)}</tr>)}</tbody>
        </table></div>
      </section>
      <section className="panel info-panel">
        <div className="card-header"><div><h2>PTB transfer</h2><p>A binary ECG experiment with a frozen hybrid encoder.</p></div></div>
        {data.ptbTransfer ? <div className="mini-stats">
          <div><span>ROC-AUC</span><strong>{percent(data.ptbTransfer.rocAuc)}</strong></div>
          <div><span>Binary F1</span><strong>{percent(data.ptbTransfer.f1)}</strong></div>
          <div><span>Test beats</span><strong>{data.ptbTransfer.testRows.toLocaleString("en")}</strong></div>
        </div> : <p className="state-panel">PTB results are unavailable.</p>}
        <div className="card-header compact"><div><h2>Imbalance ablation</h2><p>Random Forest validation results by sampling strategy.</p></div></div>
        <div className="table-scroll"><table><thead><tr><th>Method</th><th>Macro-F1</th><th>S recall</th><th>F recall</th></tr></thead>
          <tbody>{data.imbalance.map((row) => <tr key={row.method}><td>{row.method}</td><td>{percent(row.macroF1)}</td><td>{percent(row.sRecall)}</td><td>{percent(row.fRecall)}</td></tr>)}</tbody>
        </table></div>
      </section>
    </div>
  </>;
}
