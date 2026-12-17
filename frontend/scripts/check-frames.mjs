// Build guard for embedded frames (DFX-12). Fails the build when an <iframe>
// in src/ could run code with the app's origin:
//   * every <iframe> needs a sandbox attribute, except a PDF frame marked with
//     a "frame-guard: unsandboxed-pdf" comment just above it (Chrome won't
//     show PDFs in sandboxed frames; its viewer is isolated anyway);
//   * no frame may combine allow-scripts with allow-same-origin, which would
//     let its scripts remove the sandbox.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const root = new URL("../src", import.meta.url).pathname;
const files = [];
(function walk(dir) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else if (/\.(tsx|ts|jsx|js|html)$/.test(name)) files.push(p);
  }
})(root);

const problems = [];
for (const file of files) {
  const src = readFileSync(file, "utf8");
  for (const m of src.matchAll(/<iframe\b[^>]*>/gs)) {
    const tag = m[0];
    const line = src.slice(0, m.index).split("\n").length;
    const where = `${relative(process.cwd(), file)}:${line}`;
    const before = src.slice(Math.max(0, m.index - 200), m.index);
    const sandbox = /\bsandbox\s*=\s*(?:"([^"]*)"|'([^']*)'|\{[^}]*\})/.exec(tag);
    if (!sandbox && !/frame-guard:\s*unsandboxed-pdf/.test(before))
      problems.push(`${where}: <iframe> without a sandbox attribute`);
    const value = sandbox ? sandbox[0] : "";
    if (/allow-scripts/.test(value) && /allow-same-origin/.test(value))
      problems.push(`${where}: sandbox combines allow-scripts with allow-same-origin`);
  }
}

if (problems.length) {
  console.error("Unsafe frames (see DFX-12):\n  " + problems.join("\n  "));
  process.exit(1);
}
console.log(`check-frames: ${files.length} files OK`);
