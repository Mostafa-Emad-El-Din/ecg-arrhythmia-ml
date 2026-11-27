"use client";

import { useEffect, useId, useRef, useState } from "react";
import { Heartbeat } from "@phosphor-icons/react";
import { sampleRate } from "@/lib/ecg";

const left = 51;
const right = 16;
const top = 23;
const bottom = 47;

export function Waveform({ beat, saliency }: { beat?: number[]; saliency?: number[] | null }) {
  const id = useId();
  const chart = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(860);
  const [cursor, setCursor] = useState<number>();
  const hasBeat = Boolean(beat?.length);
  useEffect(() => {
    const element = chart.current;
    if (!hasBeat || !element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(245, Math.floor(entry.contentRect.width))));
    observer.observe(element);
    return () => observer.disconnect();
  }, [hasBeat]);
  if (!beat?.length) return <div className="wave-empty"><Heartbeat size={30} weight="duotone" /><span>Upload a CSV or strip image to inspect the waveform.</span></div>;

  const height = width < 450 ? 224 : 302;
  const min = Math.min(0, ...beat);
  const max = Math.max(1, ...beat);
  const gridWidth = width - left - right;
  const gridHeight = height - top - bottom;
  const x = (index: number) => left + index / (beat.length - 1) * gridWidth;
  const y = (sample: number) => top + (max - sample) / (max - min) * gridHeight;
  const points = beat.map((sample, index) => x(index).toFixed(2) + "," + y(sample).toFixed(2)).join(" ");
  const fill = left + "," + (height - bottom) + " " + points + " " + x(beat.length - 1) + "," + (height - bottom);
  const labels = width < 405 ? [0, 500, 1000] : [0, 250, 500, 750, 1000, 1250];
  const focus = cursor == null ? null : { time: Math.round(cursor * 1000 / sampleRate), value: beat[cursor] };

  return <div className="wave-plot" ref={chart}>
    <svg className="wave-svg" viewBox={"0 0 " + width + " " + height} role="img" aria-label="ECG waveform over time"
      onPointerLeave={() => setCursor(undefined)} onPointerMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        const local = (event.clientX - rect.left) / rect.width * width;
        setCursor(Math.min(beat.length - 1, Math.max(0, Math.round((local - left) / gridWidth * (beat.length - 1)))));
      }}>
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="#c44d66" stopOpacity=".18" />
          <stop offset="100%" stopColor="#c44d66" stopOpacity="0" />
        </linearGradient>
      </defs>
      {saliency?.slice(0, beat.length - 1).map((value, index) => <rect key={index} x={x(index)} y={top}
        width={gridWidth / (beat.length - 1) + .2} height={gridHeight} fill="#7a5af8" opacity={value * .22} />)}
      {[0, .25, .5, .75, 1].map((rate) => {
        const sample = min + (max - min) * rate;
        return <g key={rate} className="wave-axis">
          <line x1={left} x2={width - right} y1={y(sample)} y2={y(sample)} />
          <text x={left - 9} y={y(sample) + 4} textAnchor="end">{sample.toFixed(2)}</text>
        </g>;
      })}
      {labels.map((value) => {
        const at = x(value / 1000 * sampleRate);
        return <g key={value} className="wave-axis"><line x1={at} x2={at} y1={top} y2={height - bottom} />
          <text x={at} y={height - bottom + 21} textAnchor="middle">{value}</text></g>;
      })}
      <text className="axis-caption" x={(left + width - right) / 2} y={height - 5} textAnchor="middle">Time (ms)</text>
      <polygon points={fill} fill={"url(#" + id + ")"} />
      <polyline points={points} fill="none" stroke="#c44d66" strokeWidth={2.3} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      {cursor != null && <g>
        <line x1={x(cursor)} x2={x(cursor)} y1={top} y2={height - bottom} stroke="#8e7a7a" strokeDasharray="4 4" />
        <circle cx={x(cursor)} cy={y(beat[cursor])} r="4.5" fill="#c44d66" stroke="#fffdfc" strokeWidth="2" />
      </g>}
    </svg>
    {focus && <output className="wave-tooltip">{focus.time} ms · {focus.value.toFixed(3)} amplitude</output>}
  </div>;
}
