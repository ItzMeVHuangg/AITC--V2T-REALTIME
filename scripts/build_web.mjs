// Builds the static site for Vercel: the display page (/), the attendee page (/live), the control page (/control)
// and config.js, which tells both pages where the realtime server (Render) is.
// Vercel cannot run the realtime server itself: it needs a long-lived WebSocket and a background pipeline.
import { cpSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "public");
const api = (process.env.V2T_API_URL || "").trim().replace(/\/+$/, "");
if (!/^https:\/\/[^/\s'"]+$/.test(api)) {
  console.error("Set V2T_API_URL to the realtime server's address, e.g. https://v2t-realtime.onrender.com");
  process.exit(1);
}
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const page of ["index.html", "control.html", "live.html"]) cpSync(join(root, "v2t", "static", page), join(out, page));
writeFileSync(join(out, "config.js"), `window.V2T_API = ${JSON.stringify(api)};\n`);
console.log(`Built ${out} → server ${api}`);
