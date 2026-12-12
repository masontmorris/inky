// Run with Node 20+ from the client bundle, or after npm run build.
import { lookup } from "node:dns/promises";
import { readFileSync, readdirSync } from "node:fs";
import { createServer, request } from "node:http";
import { extname } from "node:path";

const input = process.argv[2];
if (!input || !/^(?:http:\/\/)?[a-z0-9.-]+(?::\d+)?\/?$/i.test(input)) {
  console.error("Usage: node client.mjs <Tailscale IPv4 or MagicDNS name>[:8765]");
  process.exit(1);
}
const target = new URL(input.includes("://") ? input : "http://" + input);
const { address } = await lookup(target.hostname, { family: 4 });
const [a, b] = address.split(".").map(Number);
if (a !== 100 || b < 64 || b > 127) {
  throw new Error("Server must resolve to a Tailscale IPv4 address.");
}
const port = Number(process.env.INKY_CLIENT_PORT || 5173);
const host = "127.0.0.1:" + port;
const mime = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript",
  ".css": "text/css", ".svg": "image/svg+xml",
  ".webmanifest": "application/manifest+json",
};
const dist = new URL("./dist/", import.meta.url);
const files = new Map();
for (const name of readdirSync(dist, { recursive: true })) {
  const type = mime[extname(name)];
  if (!type) continue;
  const path = name.replaceAll("\\", "/");
  files.set("/" + path, { type, data: readFileSync(new URL(path, dist)) });
}
if (!files.has("/index.html")) throw new Error("Missing dist/index.html. Run npm run build.");

createServer((req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Frame-Options", "DENY");
  if (req.headers.host !== host || (req.headers.origin && req.headers.origin !== "http://" + host)) {
    return res.writeHead(403).end();
  }
  const path = req.url.split("?")[0];
  if (!path.startsWith("/api/")) {
    const file = files.get(path === "/" ? "/index.html" : path);
    if (!file) return res.writeHead(404).end();
    return res.writeHead(200, { "Content-Type": file.type }).end(file.data);
  }

  const headers = {};
  for (const key of ["authorization", "content-type", "content-length", "accept"]) {
    if (req.headers[key]) headers[key] = req.headers[key];
  }
  const upstream = request({
    hostname: address, port: target.port || 8765, method: req.method,
    path: req.url, headers,
  }, (reply) => {
    res.writeHead(reply.statusCode, {
      "Content-Type": reply.headers["content-type"] || "application/json",
    });
    res.flushHeaders();
    reply.on("error", () => res.destroy());
    reply.pipe(res);
  });
  upstream.on("socket", (socket) => {
    if (!socket.connecting) return;
    const timer = setTimeout(() => upstream.destroy(), 8000);
    socket.once("connect", () => clearTimeout(timer));
    socket.once("close", () => clearTimeout(timer));
  });
  upstream.on("error", () => {
    if (res.headersSent) res.destroy();
    else res.writeHead(502).end("Cannot reach the Inky server over Tailscale.");
  });
  res.on("close", () => upstream.destroy());
  req.pipe(upstream);
}).listen(port, "127.0.0.1", () => console.log("Open http://" + host));
