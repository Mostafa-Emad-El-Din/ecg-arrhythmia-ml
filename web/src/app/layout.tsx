import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CardioTrace | ECG Research Lab",
  description: "Classify ECG beats in your browser and compare six models on held-out test data.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
