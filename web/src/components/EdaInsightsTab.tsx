"use client";

import { useEffect, useState } from "react";
import { ChartBar, Cube, Database, Stack } from "@phosphor-icons/react";
import { classCodes, classColors, classNames, getAsset, percent, type Dataset } from "@/lib/ecg";

const figures = [
  ["01_class_distribution", "Class distribution", "Beat counts by class on linear and log scales."],
  ["02_mean_waveforms_by_class", "Average waveforms", "Mean amplitude and one standard deviation for each AAMI class."],
  ["03_feature_correlation_heatmap", "Feature correlations", "Pearson correlations among 15 time-domain and wavelet features."],
  ["04_pca_tsne_embeddings", "PCA and t-SNE", "Projections of a stratified sample of 5,000 training beats."],
  ["05_denoising_comparison", "Wavelet denoising", "The same beat before and after db4 soft-thresholding."],
  ["06_rf_feature_importance", "Random Forest importance", "Top 20 features by importance."],
  ["07_xgb_feature_importance", "XGBoost importance", "Top 20 features by importance."],
];

export function EdaInsightsTab() {
  const [dataset, setDataset] = useState<Dataset>();
  const [error, setError] = useState("");
  useEffect(() => {
    getAsset<Dataset>("/reports/dataset.json").then(setDataset).catch(() => setError("Couldn’t load the dataset summary. Refresh to try again."));
  }, []);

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
    <div className="fig-grid">{figures.map(([file, title, copy]) => <figure className="panel figure" key={file}>
      <figcaption><h2>{title}</h2><p>{copy}</p></figcaption>
      <a href={"/reports/figures/" + file + ".png"} target="_blank" rel="noreferrer">
        {/* Generated scientific plots retain their original aspect ratio. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={"/reports/figures/" + file + ".png"} loading="lazy" alt={title} />
      </a>
    </figure>)}</div>
    <p className="runtime-note"><Database size={15} /> <a href="https://www.kaggle.com/datasets/shayanfazeli/heartbeat">ECG Heartbeat Categorization Dataset on Kaggle</a></p>
  </>;
}
