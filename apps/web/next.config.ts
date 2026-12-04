import type { NextConfig } from "next";
import createNextIntlPlugin from "next-intl/plugin";

import { loadRootEnv } from "./src/lib/load-env";

loadRootEnv();

const nextConfig: NextConfig = {
  // The contract package ships TypeScript source.
  transpilePackages: ["@saha/contract"],
  poweredByHeader: false,
  // `next dev` would otherwise write an AGENTS.md here on every run. The project's agent
  // instructions live in the root CLAUDE.md.
  agentRules: false,
  experimental: { agentUpgrade: false },
};

export default createNextIntlPlugin("./src/i18n/request.ts")(nextConfig);
