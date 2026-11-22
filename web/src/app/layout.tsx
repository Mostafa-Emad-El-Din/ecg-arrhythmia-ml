import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CardioTrace | ECG Research Lab",
  description: "Explore single-beat ECG classification, dataset findings, and model benchmarks.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
