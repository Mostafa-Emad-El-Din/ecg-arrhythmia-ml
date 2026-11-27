"use client";

import { useEffect, useState } from "react";
import { ChartBar, Cube, Database, MagnifyingGlassPlus, Stack, X } from "@phosphor-icons/react";
import { classCodes, classColors, classNames, getAsset, percent, type Dataset } from "@/lib/ecg";

type FigureItem = {
  file: string;
  title: string;
  copy: string;
  wide?: boolean;
  paired?: boolean;
};

const figures: FigureItem[] = [
  {
    file: "02_mean_waveforms_by_class",
    title: "Average waveforms",
    copy: "Mean amplitude and one standard deviation for each AAMI class.",
    wide: true,
  },
  {
    file: "01_class_distribution",
    title: "Class distribution",
    copy: "Beat counts by class on linear and log scales.",
    paired: true,
  },
  {
    file: "04_pca_tsne_embeddings",
    title: "PCA and t-SNE",
    copy: "Projections of a stratified sample of 5,000 training beats.",
    paired: true,
  },
  {
    file: "06_rf_feature_importance",
    title: "Random Forest importance",
    copy: "Top 20 features by importance.",
  },
  {
    file: "07_xgb_feature_importance",
    title: "XGBoost importance",
    copy: "Top 20 features by importance.",
  },
  {
    file: "05_denoising_comparison",
    title: "Wavelet denoising",
    copy: "The same beat before and after db4 soft-thresholding.",
    wide: true,
  },
  {
    file: "03_feature_correlation_heatmap",
    title: "Feature correlations",
    copy: "Pearson correlations among 15 time-domain and wavelet features.",
  },
];

export function EdaInsightsTab() {
  const [dataset, setDataset] = useState<Dataset>();
  const [error, setError] = useState("");
  const [activeFigure, setActiveFigure] = useState<FigureItem | null>(null);

  useEffect(() => {
    getAsset<Dataset>("/reports/dataset.json").then(setDataset).catch(() => setError("Couldn’t load the dataset summary. Refresh to try again."));
  }, []);

  useEffect(() => {
    if (!activeFigure) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setActiveFigure(null);
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [activeFigure]);

  if (error) return <div className="panel state-panel" role="alert">{error}</div>;
  if (!dataset) return <div className="panel state-panel">Loading dataset summary…</div>;
  const total = (values: number[]) => values.reduce((sum, value) => sum + value, 0);
  const train = total(dataset.train);
  const test = total(dataset.test);
  const number = new Intl.NumberFormat("en");
  const stats = [
    { label: "Training beats", value: number.format(train), icon: Database },
    { label: "Held out test beats", value: number.format(test), icon: Cube },
    { label: "AAMI classes", value: classCodes.length, icon: Stack },
    { label: "Samples per beat", value: dataset.samplesPerBeat, icon: ChartBar },
  ];

  return <>
    <div className="stat-grid">{stats.map(({ icon: Icon, label, value }) =>
      <section className="panel stat" key={label}><Icon size={18} /><span>{label}</span><strong>{value}</strong></section>)}</div>
    <section className="panel info-panel">
      <div className="card-header"><div><h2>Class balance</h2>
        <p>Normal beats make up {percent(dataset.train[0] / train)} of the training split. Fusion beats make up {percent(dataset.train[3] / train)}.</p></div></div>
      <div className="table-scroll"><table><thead><tr><th>AAMI class</th><th>Training beats</th><th>Test beats</th><th>Training share</th></tr></thead>
        <tbody>{classCodes.map((code, i) => <tr key={code}>
          <td><span className="table-class"><i style={{ background: classColors[i] }} />{code} · {classNames[i]}</span></td>
          <td>{number.format(dataset.train[i])}</td><td>{number.format(dataset.test[i])}</td><td>{percent(dataset.train[i] / train)}</td>
        </tr>)}</tbody></table></div>
    </section>
    <div className="eda-fig-grid">
      {figures.map((fig) => (
        <figure
          className={`panel eda-figure ${fig.wide ? "eda-figure-wide" : ""} ${fig.paired ? "eda-figure-paired" : ""}`}
          key={fig.file}
        >
          <figcaption className="eda-figure-head">
            <div>
              <h2>{fig.title}</h2>
              <p>{fig.copy}</p>
            </div>
            <span className="eda-zoom-hint" aria-hidden="true">
              <MagnifyingGlassPlus size={16} />
            </span>
          </figcaption>
          <button
            type="button"
            className="eda-figure-btn"
            onClick={() => setActiveFigure(fig)}
            aria-label={`Enlarge ${fig.title}`}
          >
            {fig.paired ? (
              <span className="eda-figure-frame">
                {/* Generated scientific plots retain their original aspect ratio. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={`/reports/figures/${fig.file}.png`}
                  loading="lazy"
                  alt={fig.title}
                  className="eda-figure-img"
                />
              </span>
            ) : (
              <>
                {/* Generated scientific plots retain their original aspect ratio. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={`/reports/figures/${fig.file}.png`}
                  loading="lazy"
                  alt={fig.title}
                  className="eda-figure-img"
                />
              </>
            )}
          </button>
        </figure>
      ))}
    </div>
    <p className="runtime-note"><Database size={15} /> <a href="https://www.kaggle.com/datasets/shayanfazeli/heartbeat">ECG Heartbeat Categorization Dataset on Kaggle</a></p>

    {activeFigure && (
      <div
        className="eda-lightbox-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label={activeFigure.title}
        onClick={(event) => {
          if (event.target === event.currentTarget) {
            setActiveFigure(null);
          }
        }}
      >
        <div className="eda-lightbox-card">
          <div className="eda-lightbox-head">
            <div>
              <h2 className="title-3">{activeFigure.title}</h2>
              <p className="body-6 eda-lightbox-copy">{activeFigure.copy}</p>
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setActiveFigure(null)}
              aria-label="Close figure preview"
              title="Close (Esc)"
              autoFocus
            >
              <X size={18} />
            </button>
          </div>
          <div className="eda-lightbox-body">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={`/reports/figures/${activeFigure.file}.png`}
              alt={activeFigure.title}
              className="eda-lightbox-img"
            />
          </div>
        </div>
      </div>
    )}
  </>;
}
