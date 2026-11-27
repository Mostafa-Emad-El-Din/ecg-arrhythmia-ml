"use client";

import { useEffect, useId, useRef, useState } from "react";
import {
  CaretDown,
  CaretLeft,
  CaretRight,
  Check,
  CheckCircle,
  Cpu,
  DownloadSimple,
  FileCsv,
  Heartbeat,
  ImageSquare,
  ListChecks,
  PaperPlaneTilt,
  Sparkle,
  WarningCircle,
  Waveform as WaveformIcon,
  X,
} from "@phosphor-icons/react";
import { apiBatch, apiPredict, type Health } from "@/lib/api";
import {
  classCodes,
  classColors,
  classNames,
  errorMessage,
  getAsset,
  models,
  parseCsv,
  percent,
  type Model,
  type Prediction,
} from "@/lib/ecg";
import { explainPrediction } from "@/lib/ecgExplain";
import { maxStripSeconds, minStripSeconds, readImageBeat } from "@/lib/ecgImage";
import { prepareBrowserModel } from "@/lib/onnxFallback";
import { BrandMark } from "./BrandMark";
import { Waveform } from "./Waveform";

export type AnalysisSession = {
  id: string;
  title: string;
  model: Model;
  kind: "sample" | "csv" | "image";
  beatCount: number;
  rows: number[][];
  predictions: Prediction[];
  runtime: string;
  createdAt: string;
};

type StagedInput =
  | { kind: "csv"; name: string; rows: number[][] }
  | { kind: "sample"; name: string; rows: number[][] }
  | { kind: "image"; name: string; file: File };

function getGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return "Good morning";
  if (hour < 18) return "Good afternoon";
  return "Good evening";
}

function SessionCard({
  session,
}: {
  session: AnalysisSession;
}) {
  const [selectedBeat, setSelectedBeat] = useState(0);
  const [filter, setFilter] = useState("all");

  const beat = session.predictions[selectedBeat]?.waveform ?? session.rows[selectedBeat];
  const prediction = session.predictions[selectedBeat];
  if (!beat || !prediction) return null;

  const explanation = explainPrediction(beat, prediction, session.model);
  const isGood = explanation.verdict === "good";
  const topProb = prediction.probabilities[prediction.label] ?? 0;

  function downloadCsv() {
    const header = "row,class," + classCodes.map((label) => "p_" + label).join(",");
    const csvRows = session.predictions.map((item, index) =>
      [index + 1, classCodes[item.label], ...item.probabilities].join(","),
    );
    const url = URL.createObjectURL(new Blob([[header, ...csvRows].join("\n")], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "cardiotrace-predictions.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <div className="chat-thread-pair">
      <div className="msg-user-row">
        <div className="msg-user-bubble">
          <span className="msg-user-tag caption-4">
            {session.kind === "image" ? <ImageSquare size={14} /> : <FileCsv size={14} />}
            {session.kind === "image" ? "ECG image" : session.kind === "csv" ? "CSV upload" : "Sample beat"}
          </span>
          <p className="body-5">{session.title}</p>
          <span className="caption-5 msg-user-meta">
            {session.beatCount} {session.beatCount === 1 ? "beat" : "beats"} · {models[session.model]}
          </span>
        </div>
      </div>

      <article className="msg-assistant-card" aria-label="ECG analysis result">
        <div className="assistant-head">
          <div className="assistant-identity">
            <span className="assistant-avatar">
              <BrandMark size={18} />
            </span>
            <div>
              <strong className="title-4">CardioTrace</strong>
              <span className="caption-5 assistant-subtitle">
                {models[session.model]} · {session.runtime} · {prediction.latencyMs.toFixed(1)} ms
              </span>
            </div>
          </div>

          <div className={`verdict-pill ${isGood ? "verdict-good" : "verdict-bad"}`}>
            {isGood ? <CheckCircle size={16} weight="fill" /> : <WarningCircle size={16} weight="fill" />}
            <span className="caption-3">
              {isGood ? "Good · Normal" : "Abnormal · Review"} ({classCodes[prediction.label]})
            </span>
          </div>
        </div>

        <div className="assistant-wave-box">
          <div className="wave-toolbar">
            <div>
              <h3 className="title-4">ECG waveform</h3>
              <p className="caption-5">187 samples at 125 Hz</p>
            </div>
            {session.rows.length > 1 && (
              <div className="pager">
                <button
                  aria-label="Previous beat"
                  type="button"
                  onClick={() => setSelectedBeat((i) => Math.max(0, i - 1))}
                  disabled={selectedBeat === 0}
                >
                  <CaretLeft size={15} />
                </button>
                <span>
                  <strong>{selectedBeat + 1}</strong> / {session.rows.length}
                </span>
                <button
                  aria-label="Next beat"
                  type="button"
                  onClick={() => setSelectedBeat((i) => Math.min(session.rows.length - 1, i + 1))}
                  disabled={selectedBeat >= session.rows.length - 1}
                >
                  <CaretRight size={15} />
                </button>
              </div>
            )}
          </div>

          <Waveform beat={beat} saliency={prediction.saliency} />

          {prediction.attribution && (
            <div className="wave-foot">
              <span>
                <i className="legend signal" /> ECG signal
              </span>
              <span>
                <i className="legend attention" /> {prediction.attribution}
              </span>
            </div>
          )}
        </div>

        <div className="explanation-box">
          <div className="explanation-head">
            <h4 className="title-4">{explanation.headline}</h4>
            <span className="confidence-chip caption-4">{(topProb * 100).toFixed(1)}% confidence</span>
          </div>
          <p className="body-6 explanation-summary">{explanation.summary}</p>
          <ul className="explanation-list">
            {explanation.reasons.map((reason, idx) => (
              <li key={idx} className="body-6">
                {reason}
              </li>
            ))}
          </ul>
          <div className="metric-chips">
            <div className="metric-chip">
              <span className="caption-5">Peak timing</span>
              <strong className="caption-3">{explanation.metrics.peakMs} ms</strong>
            </div>
            <div className="metric-chip">
              <span className="caption-5">QRS energy focus</span>
              <strong className="caption-3">{Math.round(explanation.metrics.sharpnessRatio * 100)}%</strong>
            </div>
            <div className="metric-chip">
              <span className="caption-5">Class margin</span>
              <strong className="caption-3">{explanation.metrics.marginPct.toFixed(1)} pts</strong>
            </div>
          </div>
        </div>

        <div className="prob-section">
          <h4 className="title-5 prob-title">AAMI class probabilities</h4>
          <div className="probabilities">
            {classCodes.map((code, index) => (
              <div className="prob-row" key={code}>
                <i style={{ background: classColors[index] }} />
                <span title={classNames[index]}>{code}</span>
                <div className="meter">
                  <div
                    style={{
                      width: (prediction.probabilities[index] || 0) * 100 + "%",
                      background: classColors[index],
                    }}
                  />
                </div>
                <output>{percent(prediction.probabilities[index] ?? 0)}</output>
              </div>
            ))}
          </div>
        </div>

        {session.predictions.length > 1 && (
          <div className="batch-inside">
            <div className="batch-inside-head">
              <div>
                <h4 className="title-4">Batch results</h4>
                <p className="caption-5">{session.predictions.length} beats analyzed</p>
              </div>
              <div className="batch-inside-actions">
                <label className="filter-compact">
                  <ListChecks size={15} />
                  <select
                    aria-label="Filter predicted class"
                    value={filter}
                    onChange={(event) => setFilter(event.target.value)}
                  >
                    <option value="all">All classes</option>
                    {classCodes.map((code) => (
                      <option key={code} value={code}>
                        {code}
                      </option>
                    ))}
                  </select>
                </label>
                <button className="secondary button-sm" type="button" onClick={downloadCsv}>
                  <DownloadSimple size={15} /> Download CSV
                </button>
              </div>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Beat</th>
                    <th>Predicted class</th>
                    <th>Probability</th>
                  </tr>
                </thead>
                <tbody>
                  {session.predictions.map((item, index) =>
                    filter === "all" || filter === classCodes[item.label] ? (
                      <tr key={index} className={index === selectedBeat ? "row-selected" : undefined}>
                        <td>
                          <button
                            type="button"
                            className="text-button"
                            onClick={() => setSelectedBeat(index)}
                          >
                            Beat {index + 1}
                          </button>
                        </td>
                        <td>
                          {classCodes[item.label]} · {classNames[item.label]}
                        </td>
                        <td>{percent(item.probabilities[item.label] ?? 0)}</td>
                      </tr>
                    ) : null,
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </article>
    </div>
  );
}

function ModelSelector({
  value,
  disabled,
  onChange,
}: {
  value: Model;
  disabled: boolean;
  onChange: (model: Model) => void;
}) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);

  useEffect(() => {
    if (!open) return;

    function handlePointerDown(event: MouseEvent) {
      if (!containerRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setOpen(false);
        buttonRef.current?.focus();
      }
    }

    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  return (
    <div className="model-picker-wrap" ref={containerRef}>
      {open && (
        <div className="model-menu" role="listbox" aria-label="Select classification model">
          {Object.entries(models).map(([id, label]) => {
            const active = id === value;
            return (
              <button
                key={id}
                type="button"
                role="option"
                aria-selected={active}
                className={`model-option ${active ? "active" : ""}`}
                onClick={() => {
                  onChange(id as Model);
                  setOpen(false);
                  buttonRef.current?.focus();
                }}
              >
                <span>{label}</span>
                {active && <Check size={14} weight="bold" className="model-check" aria-hidden="true" />}
              </button>
            );
          })}
        </div>
      )}

      <button
        ref={buttonRef}
        type="button"
        className="model-picker-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Select classification model"
        disabled={disabled}
        onClick={() => setOpen((prev) => !prev)}
      >
        <Cpu size={15} className="model-picker-icon" aria-hidden="true" />
        <span>{models[value]}</span>
        <CaretDown
          size={14}
          className={`model-caret ${open ? "open" : ""}`}
          aria-hidden="true"
        />
      </button>
    </div>
  );
}

export function ChatWorkspace({
  service,
  sessions,
  activeSessionId,
  onAddSession,
}: {
  service?: Health;
  sessions: AnalysisSession[];
  activeSessionId: string | null;
  onAddSession: (session: AnalysisSession) => void;
}) {
  const [greeting, setGreeting] = useState("Hello");
  const [model, setModel] = useState<Model>("hybrid");
  const [denoise, setDenoise] = useState(false);
  const [staged, setStaged] = useState<StagedInput | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [duration, setDuration] = useState("0.416");
  const [rotation, setRotation] = useState("0");
  const [working, setWorking] = useState("");
  const [error, setError] = useState("");

  const csvInputId = useId();
  const imageInputId = useId();
  const scrollRef = useRef<HTMLDivElement>(null);
  const stagedImageFile = staged?.kind === "image" ? staged.file : null;

  useEffect(() => {
    setGreeting(getGreeting());
  }, []);

  useEffect(() => {
    if (!stagedImageFile) {
      setPreviewUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(stagedImageFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [stagedImageFile]);

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null;
  const usingApi = Boolean(service?.models.includes(model));
  const applyDenoising = denoise && usingApi;

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [activeSession?.id, working]);

  async function stageCsv(file?: File) {
    setError("");
    setStaged(null);
    setWorking("Reading CSV…");
    try {
      if (file && file.size > 4 * 1024 * 1024) {
        throw new Error("Choose a CSV file no larger than 4 MiB.");
      }
      const text = file ? await file.text() : await getAsset<string>("/samples/sample_inference_beats.csv", "text");
      const rows = parseCsv(text);
      setStaged(file ? { kind: "csv", name: file.name, rows } : { kind: "sample", name: "MIT BIH sample beats", rows });
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setWorking("");
    }
  }

  function handleImageFile(file?: File) {
    if (!file) return;
    setError("");
    setRotation("0");
    setStaged({ kind: "image", name: file.name, file });
  }

  async function runAnalysis() {
    if (!staged || working) return;
    setError("");

    let rows: number[][] = [];
    const title = staged.name;
    const kind = staged.kind;

    try {
      if (staged.kind === "image") {
        const seconds = Number(duration);
        if (!Number.isFinite(seconds) || seconds < minStripSeconds || seconds > maxStripSeconds) {
          throw new Error(`Enter a crop duration between ${minStripSeconds} and ${maxStripSeconds} seconds.`);
        }
        setWorking("Extracting waveform from image…");
        const beat = await readImageBeat(staged.file, seconds, Number(rotation));
        rows = [beat];
      } else {
        rows = staged.rows;
      }

      const isBatch = rows.length > 1;
      let predictions: Prediction[] = [];
      let runtimeLabel = "Browser ONNX";

      if (!usingApi) {
        setWorking(`Loading ${models[model]}…`);
        const predict = await prepareBrowserModel(model);
        setWorking(isBatch ? `Classifying ${rows.length} beats…` : "Classifying beat…");
        for (const beat of rows) {
          predictions.push(await predict(beat));
        }
        runtimeLabel = "Browser ONNX";
      } else {
        try {
          setWorking(isBatch ? `Classifying ${rows.length} beats…` : "Classifying beat…");
          if (isBatch) {
            predictions = await apiBatch(rows, model, applyDenoising);
          } else {
            predictions = [await apiPredict(rows[0], model, applyDenoising)];
          }
          runtimeLabel = "FastAPI CPU";
        } catch (reason) {
          if (applyDenoising) throw reason;
          setWorking(`Loading ${models[model]}…`);
          const predict = await prepareBrowserModel(model);
          setWorking(isBatch ? `Classifying ${rows.length} beats…` : "Classifying beat…");
          for (const beat of rows) {
            predictions.push(await predict(beat));
          }
          runtimeLabel = "Browser ONNX";
        }
      }

      const newSession: AnalysisSession = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        title,
        model,
        kind,
        beatCount: rows.length,
        rows,
        predictions,
        runtime: runtimeLabel,
        createdAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };

      onAddSession(newSession);
      setStaged(null);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setWorking("");
    }
  }

  return (
    <div className="chat-stage">
      <div className="chat-scroll" ref={scrollRef}>
        {!activeSession && !working ? (
          <section className="greeting-empty" aria-label="Welcome">
            <div className="greeting-mark">
              <BrandMark size={30} />
            </div>
            <h1 className="heading-3 greeting-title">{greeting}. Ready to inspect an ECG.</h1>
            <p className="body-3 greeting-copy">
              Upload an ECG recording or heartbeat image, choose a model, and get an instant classification.
            </p>

            <div className="option-cards">
              <label className="option-card" htmlFor={csvInputId}>
                <span className="option-icon">
                  <FileCsv size={22} weight="duotone" />
                </span>
                <strong className="title-3">Upload CSV</strong>
                <span className="body-6">187 samples per row, no header. Up to 1,000 beats.</span>
              </label>

              <label className="option-card" htmlFor={imageInputId}>
                <span className="option-icon">
                  <ImageSquare size={22} weight="duotone" />
                </span>
                <strong className="title-3">Upload ECG image</strong>
                <span className="body-6">Cropped PNG or JPEG strip showing one complete beat on a light background.</span>
              </label>
            </div>

            <button
              type="button"
              className="sample-shortcut button-sm"
              onClick={() => void stageCsv()}
              disabled={Boolean(working)}
            >
              <Sparkle size={15} weight="fill" />
              Try sample MIT BIH beats
            </button>
          </section>
        ) : (
          <div className="chat-messages">
            {activeSession && <SessionCard key={activeSession.id} session={activeSession} />}
            {working && (
              <div className="skeleton-card" role="status" aria-live="polite">
                <div className="skeleton-head">
                  <div className="skeleton-line short" />
                  <span className="caption-4 working-label">{working}</span>
                </div>
                <div className="skeleton-wave" />
                <div className="skeleton-line long" />
                <div className="skeleton-line medium" />
              </div>
            )}
          </div>
        )}
      </div>

      <div className="composer-dock">
        <div className="composer-box">
          {error && (
            <p className="composer-error body-6" role="alert">
              <WarningCircle size={16} weight="fill" />
              <span>{error}</span>
            </p>
          )}

          {staged && (
            <div className="staged-bar">
              <div className="staged-file">
                {staged.kind === "image" ? (
                  previewUrl ? (
                    // Local object URL preview of the user's selected ECG strip image.
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={previewUrl} alt={staged.name} className="staged-thumb" />
                  ) : (
                    <span className="staged-icon-box" aria-hidden="true">
                      <ImageSquare size={18} />
                    </span>
                  )
                ) : (
                  <span className="staged-icon-box" aria-hidden="true">
                    <FileCsv size={18} />
                  </span>
                )}

                <div className="staged-meta">
                  <span className="body-5 staged-name" title={staged.name}>
                    {staged.name}
                  </span>
                  <span className="staged-badge">
                    {staged.kind === "image"
                      ? "Image strip"
                      : `${staged.rows.length} ${staged.rows.length === 1 ? "beat" : "beats"}`}
                  </span>
                </div>
              </div>

              <div className="staged-actions">
                {staged.kind === "image" && (
                  <>
                    <div className="image-params">
                      <label className="duration-inline">
                        <span className="caption-4 duration-label">Crop duration (s)</span>
                        <input
                          type="number"
                          min={minStripSeconds}
                          max={maxStripSeconds}
                          step="0.001"
                          value={duration}
                          disabled={Boolean(working)}
                          onChange={(event) => setDuration(event.target.value)}
                        />
                      </label>
                      <label className="duration-inline">
                        <span className="caption-4 duration-label">Image tilt (deg)</span>
                        <input
                          type="number"
                          min="-30"
                          max="30"
                          step="0.5"
                          value={rotation}
                          disabled={Boolean(working)}
                          onChange={(event) => setRotation(event.target.value)}
                        />
                      </label>
                    </div>
                    <span className="staged-divider" aria-hidden="true" />
                  </>
                )}

                <button
                  type="button"
                  className="icon-clear"
                  aria-label="Remove attached input"
                  title="Remove attachment"
                  onClick={() => setStaged(null)}
                  disabled={Boolean(working)}
                >
                  <X size={14} weight="bold" />
                </button>
              </div>
            </div>
          )}

          <div className="composer-controls">
            <div className="composer-attach">
              <input
                id={csvInputId}
                className="file-input"
                type="file"
                accept=".csv,text/csv"
                disabled={Boolean(working)}
                onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  if (file) void stageCsv(file);
                  event.currentTarget.value = "";
                }}
              />
              <label htmlFor={csvInputId} className={"secondary button-sm" + (working ? " disabled" : "")}>
                <FileCsv size={16} /> CSV
              </label>

              <input
                id={imageInputId}
                className="file-input"
                type="file"
                accept="image/png,image/jpeg"
                disabled={Boolean(working)}
                onChange={(event) => {
                  handleImageFile(event.currentTarget.files?.[0]);
                  event.currentTarget.value = "";
                }}
              />
              <label htmlFor={imageInputId} className={"secondary button-sm" + (working ? " disabled" : "")}>
                <ImageSquare size={16} /> Image
              </label>

              <button
                type="button"
                className="secondary button-sm"
                onClick={() => void stageCsv()}
                disabled={Boolean(working)}
              >
                <WaveformIcon size={16} /> Sample
              </button>
            </div>

            <div className="composer-model-run">
              <ModelSelector
                value={model}
                disabled={Boolean(working)}
                onChange={setModel}
              />

              {usingApi && (
                <label className="denoise-pill">
                  <input
                    type="checkbox"
                    checked={applyDenoising}
                    disabled={Boolean(working)}
                    onChange={(event) => setDenoise(event.target.checked)}
                  />
                  <span className="caption-4">db4</span>
                </label>
              )}

              <button
                type="button"
                className="primary button-md analyze-btn"
                disabled={!staged || Boolean(working)}
                onClick={() => void runAnalysis()}
              >
                <PaperPlaneTilt size={16} weight="fill" />
                {working ? "Analyzing…" : "Analyze"}
              </button>
            </div>
          </div>
        </div>
        <p className="caption-5 composer-disclaimer">
          For research and education only. All six models run locally in your browser via ONNX Runtime.
        </p>
      </div>
    </div>
  );
}
