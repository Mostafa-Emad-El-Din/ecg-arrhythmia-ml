"use client";

import { useId, useState } from "react";
import { CheckCircle, CloudSlash, Flask, Play, UploadSimple } from "@phosphor-icons/react";
import { activate, train, type Health } from "@/lib/api";
import { classCodes, errorMessage, getAsset, parseCsv, percent, type Experiment } from "@/lib/ecg";

export function RetrainTab({ service, onActivated }: { service?: Health; onActivated: () => void }) {
  const [dataset, setDataset] = useState<{ file: File; rows: number }>();
  const [epochs, setEpochs] = useState(3);
  const [rate, setRate] = useState(0.0003);
  const [freeze, setFreeze] = useState(true);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState("");
  const [result, setResult] = useState<Experiment>();
  const [active, setActive] = useState(false);
  const [error, setError] = useState("");
  const fileId = useId();
  const enabled = service?.retraining && service.models.includes("hybrid");

  async function choose(file: File) {
    setError("");
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error("Choose a CSV no larger than 4 MiB.");
      setDataset({ file, rows: parseCsv(await file.text(), true).length });
      setResult(undefined);
      setActive(false);
    } catch (reason) {
      setError(errorMessage(reason));
    }
  }

  async function sample() {
    try {
      const content = await getAsset<string>("/samples/sample_new_labeled_beats.csv", "text");
      await choose(new File([content], "sample_new_labeled_beats.csv", { type: "text/csv" }));
    } catch (reason) {
      setError(errorMessage(reason));
    }
  }

  async function run() {
    if (!dataset || !enabled) return;
    setBusy("Retraining model…");
    setError("");
    setResult(undefined);
    setActive(false);
    try {
      setResult(await train(dataset.file, epochs, rate, freeze, key));
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy("");
    }
  }

  async function apply() {
    if (!result) return;
    setBusy("Activating checkpoint…");
    setError("");
    try {
      await activate(result.checkpointId, key);
      setActive(true);
      onActivated();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy("");
    }
  }

  return <>
    {!enabled && <div className="panel service-note"><CloudSlash size={20} />
      <strong>Connect FastAPI with retraining enabled to run this experiment.</strong>
    </div>}
    <div className="fig-grid retrain-grid">
      <section className="panel info-panel">
        <div className="card-header"><div><h2>Training data and settings</h2><p id={fileId + "-hint"}>Start each row with 187 samples and end it with an AAMI label from 0 to 4. Leave out the header.</p></div><Flask className="panel-icon" size={21} /></div>
        <div className="experiment-form">
          <div className="button-row">
            <button className="secondary" type="button" onClick={() => void sample()} disabled={Boolean(busy)}>Load labeled sample</button>
            <label htmlFor={fileId} className={"secondary upload" + (busy ? " disabled" : "")}><UploadSimple size={16} /> Upload CSV</label>
            <input id={fileId} className="file-input" type="file" accept=".csv,text/csv" aria-describedby={fileId + "-hint"} disabled={Boolean(busy)}
              onChange={(event) => { const file = event.currentTarget.files?.[0]; if (file) void choose(file); event.currentTarget.value = ""; }} />
          </div>
          {dataset && <p className="file-loaded"><CheckCircle size={16} /> {dataset.rows} labeled beats · {dataset.file.name}</p>}
          <div className="form-grid">
            <label className="field"><span className="label">Epochs</span>
              <select value={epochs} disabled={Boolean(busy)} onChange={(event) => setEpochs(Number(event.target.value))}>
                {[1, 2, 3, 4, 5].map((value) => <option key={value}>{value}</option>)}
              </select>
            </label>
            <label className="field"><span className="label">Learning rate</span>
              <input type="number" min="0.000001" max="0.01" step="0.000001" value={rate} disabled={Boolean(busy)} onChange={(event) => setRate(Number(event.target.value))} />
            </label>
          </div>
          <label className="switch-line"><input type="checkbox" checked={freeze} disabled={Boolean(busy)} onChange={(event) => setFreeze(event.target.checked)} /> Freeze convolution layers</label>
          {enabled && <label className="field"><span className="label">Experiment key</span>
            <input type="password" value={key} autoComplete="off" disabled={Boolean(busy)} onChange={(event) => setKey(event.target.value)} />
          </label>}
          <button className="primary" type="button" disabled={!dataset || !enabled || !key || Boolean(busy) || rate < 0.000001 || rate > 0.01}
            onClick={() => void run()}><Play size={16} fill="currentColor" />{busy || "Run retraining"}</button>
          {error && <p className="error" role="alert">{error}</p>}
        </div>
      </section>
      <section className="panel info-panel" aria-live="polite">
        <div className="card-header"><div><h2>Validation scores</h2></div></div>
        {result ? <>
          <div className="table-scroll"><table><thead><tr><th>Metric</th><th>Before retraining</th><th>After retraining</th></tr></thead><tbody>
            <tr><td>Macro-F1</td><td>{percent(result.before.macroF1)}</td><td>{percent(result.after.macroF1)}</td></tr>
            <tr><td>Balanced accuracy</td><td>{percent(result.before.balancedAccuracy)}</td><td>{percent(result.after.balancedAccuracy)}</td></tr>
            {classCodes.map((code, index) => <tr key={code}><td>{code} recall</td><td>{percent(result.before.recall[index])}</td><td>{percent(result.after.recall[index])}</td></tr>)}
          </tbody></table></div>
          <p className="run-meta">{result.seconds.toFixed(1)} s · {result.validationRows.toLocaleString("en")} validation beats</p>
          <button type="button" className="secondary activate" disabled={active || Boolean(busy)} onClick={() => void apply()}>
            {active ? "Checkpoint active" : "Activate checkpoint"}
          </button>
        </> : <div className="wave-empty retrain-empty"><Flask size={28} /><span>Run retraining to compare scores.</span></div>}
      </section>
    </div>
  </>;
}
