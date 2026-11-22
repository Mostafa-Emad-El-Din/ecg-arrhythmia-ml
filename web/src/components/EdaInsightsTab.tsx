"use client";

import { useEffect, useState } from "react";
import { BarChart3, Boxes, Database, Layers } from "lucide-react";
import { classCodes, classColors, classNames, errorMessage, getAsset, percent, type Dataset } from "@/lib/ecg";

const figures = [
  ["01_class_distribution", "Class distribution", "Linear and log scales show how heavily the dataset favors normal beats."],
  ["02_mean_waveforms_by_class", "Waveform morphology", "Mean amplitude and one standard deviation for each AAMI class."],
  ["03_feature_correlation_heatmap", "Feature correlations", "Pearson correlations among 15 time-domain and wavelet features."],
  ["04_pca_tsne_embeddings", "Feature embeddings", "PCA and t-SNE projections of a stratified 5,000-beat training sample."],
  ["05_denoising_comparison", "Wavelet denoising", "A noisy example before and after db4 soft-thresholding."],
  ["06_rf_feature_importance", "Random Forest importance", "The 20 highest-ranked features from the fitted ensemble."],
  ["07_xgb_feature_importance", "XGBoost importance", "The 20 highest-ranked features from the fitted gradient-boosted model."],
];

export function EdaInsightsTab() {
  const [dataset, setDataset] = useState<Dataset>();
  const [error, setError] = useState("");
  useEffect(() => {
    getAsset<Dataset>("/reports/dataset.json").then(setDataset).catch((reason) => setError(errorMessage(reason)));
  }, []);

  if (error) return <div className="panel state-panel" role="alert">{error}</div>;
  if (!dataset) return <div className="panel state-panel">Loading dataset summary…</div>;
  const total = (values: number[]) => values.reduce((sum, value) => sum + value, 0);
  const train = total(dataset.train);
  const test = total(dataset.test);
  const number = new Intl.NumberFormat("en");
  const stats = [
    { label: "Training split", value: number.format(train), icon: Database },
    { label: "Held-out test split", value: number.format(test), icon: Boxes },
    { label: "AAMI classes", value: classCodes.length, icon: Layers },
    { label: "Samples per beat", value: dataset.samplesPerBeat, icon: BarChart3 },
  ];

  return <>
    <div className="stat-grid">{stats.map(({ icon: Icon, label, value }) =>
      <section className="panel stat" key={label}><Icon size={18} /><span>{label}</span><strong>{value}</strong></section>)}</div>
    <section className="panel info-panel">
      <div className="card-header"><div><h2>Class balance</h2>
        <p>Normal beats represent {percent(dataset.train[0] / train)} of the supplied training split. Fusion beats represent {percent(dataset.train[3] / train)}.</p></div></div>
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
    <p className="runtime-note"><Database size={15} /> ECG Heartbeat Categorization Dataset · <a href="https://www.kaggle.com/datasets/shayanfazeli/heartbeat">Kaggle dataset</a></p>
  </>;
}
