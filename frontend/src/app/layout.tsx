import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ML Lablator — Experiment Workspace",
  description: "A reproducible machine learning laboratory for tabular data.",
};
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>{children}</body>
    </html>
  );
}
