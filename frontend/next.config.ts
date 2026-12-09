import type { NextConfig } from "next";
const config: NextConfig = {
  devIndicators: false,
  agentRules: false,
  experimental: { agentUpgrade: false },
  async rewrites() {
    return [{ source: "/api/v1/:path*", destination: `${process.env.LAB_API_URL ?? "http://127.0.0.1:8000"}/api/v1/:path*` }];
  },
};
export default config;
