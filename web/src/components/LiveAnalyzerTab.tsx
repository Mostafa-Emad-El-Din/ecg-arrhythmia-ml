"use client";

import { useEffect, useId, useState } from "react";
import { Activity, ChevronLeft, ChevronRight, Cpu, Download, FileUp, ListFilter, Play, Waves } from "lucide-react";
import { apiBatch, apiPredict, type Health } from "@/lib/api";
import { classCodes, classColors, classNames, errorMessage, getAsset, models, parseCsv, percent, type Model, type Prediction } from "@/lib/ecg";
import { maxStripSeconds, minStripSeconds, readImageBeat } from "@/lib/ecgImage";
import { prepareBrowserModel } from "@/lib/onnxFallback";
import { Waveform } from "./Waveform";

type Source = { rows: number[][]; name: string; kind: "sample" | "csv" | "image" };
const samplePath = "/samples/sample_inference_beats.csv";

export function LiveAnalyzerTab({ service }: { service?: Health }) {
  const [source, setSource] = useState<Source>();
  const [selected, setSelected] = useState(0);
  const [model, setModel] = useState<Model>("hybrid");
  const [denoise, setDenoise] = useState(false);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [single, setSingle] = useState<{ row: number; data: Prediction }>();
  const [runtime, setRuntime] = useState("Browser · ONNX");
  const [error, setError] = useState("");
  const [working, setWorking] = useState("");
  const [filter, setFilter] = useState("all");
  const inputId = useId();
  const imageId = useId();
  const [image, setImage] = useState<File>();
  const [duration, setDuration] = useState("");

  useEffect(() => {
    let mounted = true;
    getAsset<string>(samplePath, "text").then((csv) => {
      if (mounted) {
        const sample: Source = { rows: parseCsv(csv), name: "MIT-BIH samples", kind: "sample" };
        setSource((existing) => existing ?? sample);
      }
    }).catch(() => {});
    return () => { mounted = false; };
  }, []);

  const result = single?.row === selected ? single.data : predictions[selected];
  const current = result?.waveform ?? source?.rows[selected];
  const usingApi = Boolean(service?.models.includes(model));
  const applyDenoising = denoise && usingApi;
  const canRun = Boolean(current) && !working;

  function reset() {
    setPredictions([]);
    setSingle(undefined);
    setError("");
  }

  function chooseSource(next: Source) {
    setSource(next);
    setImage(undefined);
    setSelected(0);
    setFilter("all");
    reset();
  }

  async function readUpload(file?: File) {
    if (!file) return;
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error("Choose a CSV no larger than 4 MiB.");
      chooseSource({ rows: parseCsv(await file.text()), name: file.name, kind: "csv" });
    } catch (reason) {
      setError(errorMessage(reason));
    }
  }

  async function loadSamples() {
    try {
      const csv = await getAsset<string>(samplePath, "text");
      chooseSource({ rows: parseCsv(csv), name: "MIT-BIH samples", kind: "sample" });
    } catch (reason) {
      setError(errorMessage(reason));
    }
  }

  async function loadImage() {
    if (!image) return;
    setWorking("Reading image…");
    setError("");
    try {
      const beat = await readImageBeat(image, Number(duration));
      chooseSource({ rows: [beat], name: image.name, kind: "image" });
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setWorking("");
    }
  }

  async function run(batch: boolean) {
    if (!source) return;
    const { rows } = source;
    const workingLabel = batch ? "Classifying beats…" : "Classifying beat…";
    setWorking(workingLabel);
    setError("");
    async function useBrowser() {
      setWorking("Loading " + models[model] + "…");
      const predict = await prepareBrowserModel(model);
      setWorking(workingLabel);
      if (batch) {
        const results = [];
        for (const beat of rows) results.push(await predict(beat));
        setPredictions(results);
        setSingle(undefined);
      } else {
        setSingle({ row: selected, data: await predict(rows[selected]) });
      }
      setRuntime("Browser · ONNX");
    }
    try {
      if (!usingApi) {
        await useBrowser();
      } else {
        try {
          if (batch) {
            setPredictions(await apiBatch(rows, model, applyDenoising));
            setSingle(undefined);
          } else {
            setSingle({ row: selected, data: await apiPredict(rows[selected], model, applyDenoising) });
          }
          setRuntime("FastAPI · CPU");
        } catch (reason) {
          if (applyDenoising) throw reason;
          await useBrowser();
        }
      }
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setWorking("");
    }
  }

  function download() {
    const header = "row,class," + classCodes.map((label) => "p_" + label).join(",");
    const rows = predictions.map((prediction, index) =>
      [index + 1, classCodes[prediction.label], ...prediction.probabilities].join(","));
    const url = URL.createObjectURL(new Blob([[header, ...rows].join("\n")], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "ecg-predictions.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <>
    <section className="panel controls" aria-label="Analysis controls">
      <div className="field sources">
        <span className="label">ECG beats</span>
        <div className="button-row">
          <button className="secondary" type="button" onClick={loadSamples} disabled={Boolean(working)}><Waves size={16} /> Sample beats</button>
          <label className={"secondary upload" + (working ? " disabled" : "")} htmlFor={inputId}><FileUp size={16} /> Upload CSV</label>
          <input id={inputId} className="file-input" type="file" accept=".csv,text/csv" aria-describedby={inputId + "-hint"} disabled={Boolean(working)}
            onChange={(event) => { void readUpload(event.currentTarget.files?.[0]); event.currentTarget.value = ""; }} />
          <label className={"secondary upload" + (working ? " disabled" : "")} htmlFor={imageId}><FileUp size={16} /> Upload image</label>
          <input id={imageId} className="file-input" type="file" accept="image/png,image/jpeg" disabled={Boolean(working)}
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              if (file) { setImage(file); setDuration(""); setError(""); }
              event.currentTarget.value = "";
            }} />
        </div>
      </div>
      <label className="field model-select"><span className="label">Model</span>
        <select disabled={Boolean(working)} value={model} onChange={(event) => { setModel(event.target.value as Model); reset(); }}>
          {Object.entries(models).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
        </select>
      </label>
      <label className="field denoise-field"><span className="label">Denoising</span>
        <span className="switch-line"><input type="checkbox" checked={applyDenoising} disabled={!usingApi || Boolean(working)}
          onChange={(event) => { setDenoise(event.target.checked); reset(); }} /><span>db4 filter</span></span>
      </label>
      <button className="primary analyze" type="button" disabled={!canRun} onClick={() => void run(false)}><Play size={16} fill="currentColor" />{working || "Classify beat"}</button>
      <p className="input-hint" id={inputId + "-hint"}>Use one beat per CSV row with 187 samples and no header.</p>
      {error && <p className="error span-all" role="alert">{error}</p>}
    </section>
    {image && <form className="panel image-import" onSubmit={(event) => { event.preventDefault(); void loadImage(); }}>
      <p>Use a cropped PNG or JPEG of one complete beat with a dark trace on a light background.</p>
      <div className="image-import-actions">
        <label className="field"><span className="label">Crop duration (seconds)</span>
          <input type="number" min={minStripSeconds} max={maxStripSeconds} step="0.001" required
            value={duration} disabled={Boolean(working)} onChange={(event) => setDuration(event.target.value)} />
        </label>
        <button className="secondary" type="submit" disabled={Boolean(working)}>Load beat</button>
        <button className="secondary" type="button" disabled={Boolean(working)} onClick={() => { setImage(undefined); setError(""); }}>Cancel</button>
      </div>
    </form>}
    <div className="analysis-grid">
      <section className="panel wave-card">
        <div className="card-header">
          <div><h2>ECG waveform</h2>{source && <p>{source.name}</p>}</div>
          <div className="pager">
            <button aria-label="Previous beat" type="button" onClick={() => setSelected(selected - 1)} disabled={selected === 0 || Boolean(working)}><ChevronLeft size={17} /></button>
            <span><strong>{source ? selected + 1 : 0}</strong> / {source?.rows.length ?? 0}</span>
            <button aria-label="Next beat" type="button" onClick={() => setSelected(selected + 1)} disabled={!source || selected >= source.rows.length - 1 || Boolean(working)}><ChevronRight size={17} /></button>
          </div>
        </div>
        <Waveform beat={current} saliency={result?.saliency} />
        <div className="wave-foot">
          {result?.attribution && <><span><i className="legend signal" /> ECG signal</span>
            <span><i className="legend attention" /> {result.attribution}</span></>}
          {current && <span className="wave-meta">187 samples</span>}
        </div>
      </section>
      <section className="panel result-card" aria-live="polite">
        <div className="card-header"><h2>AAMI classification</h2><Activity className="panel-icon" size={21} /></div>
        <div className="prediction">
          <span className="class-token" style={result ? { color: classColors[result.label] } : undefined}>{result ? classCodes[result.label] : "–"}</span>
          <div>{result && <span className="label">Predicted class</span>}<h3>{result ? classNames[result.label] : "No prediction yet"}</h3></div>
        </div>
        <div className="probabilities">
          {classCodes.map((code, index) => <div className="prob-row" key={code}>
            <i style={{ background: classColors[index] }} /><span title={classNames[index]}>{code}</span>
            <div className="meter"><div style={{ width: (result?.probabilities[index] || 0) * 100 + "%", background: classColors[index] }} /></div>
            <output>{result ? percent(result.probabilities[index]) : "—"}</output>
          </div>)}
        </div>
        {result && <div className="prediction-footer"><Cpu size={16} /><span>{runtime}</span>
          <strong>{result.latencyMs.toFixed(1)} ms</strong></div>}
      </section>
    </div>
    {source?.kind === "csv" && <section className="panel batch">
      <div className="card-header">
        <div><h2>Batch results</h2><p>{source.rows.length} beats in {source.name}</p></div>
        <div className="button-row">
          <button className="secondary" type="button" onClick={() => void run(true)} disabled={Boolean(working)}><Play size={16} /> Classify all beats</button>
          {predictions.length > 0 && <button className="secondary" type="button" onClick={download}><Download size={16} /> Download CSV</button>}
        </div>
      </div>
      {predictions.length > 0 && <>
        <label className="filter"><ListFilter size={16} /><select aria-label="Filter predicted class" value={filter} onChange={(event) => setFilter(event.target.value)}>
          <option value="all">All classes</option>{classCodes.map((code) => <option key={code}>{code}</option>)}</select></label>
        <div className="table-scroll"><table><thead><tr><th>Beat</th><th>Predicted class</th><th>Probability</th></tr></thead>
          <tbody>{predictions.map((prediction, index) => filter === "all" || filter === classCodes[prediction.label] ? <tr key={index}>
            <td><button type="button" className="text-button" onClick={() => setSelected(index)}>Beat {index + 1}</button></td>
            <td>{classCodes[prediction.label]} · {classNames[prediction.label]}</td><td>{percent(prediction.probabilities[prediction.label])}</td>
          </tr> : null)}</tbody>
        </table></div>
      </>}
    </section>}
    {!service && <p className="runtime-note"><Cpu size={15} /> FastAPI adds db4 denoising and Grad-CAM.</p>}
  </>;
}
