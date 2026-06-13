import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { inflateSync } from "node:zlib";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

const execFileAsync = promisify(execFile);

function decodePdfString(source) {
  return source
    .replace(/\\\\/g, "\\")
    .replace(/\\\(/g, "(")
    .replace(/\\\)/g, ")")
    .replace(/\\n/g, "\n")
    .replace(/\\r/g, "\r")
    .replace(/\\t/g, "\t")
    .replace(/\\([0-7]{1,3})/g, (_, octal) => String.fromCharCode(Number.parseInt(octal, 8)));
}

function extractTokensFromContent(content) {
  const tokens = [];
  const blocks = [...content.matchAll(/BT([\s\S]*?)ET/g)];

  for (const [, block] of blocks) {
    const matches = [
      ...block.matchAll(/\((?:\\.|[^\\)])*\)\s*Tj/g),
      ...block.matchAll(/\[(.*?)\]\s*TJ/gs)
    ];

    for (const match of matches) {
      if (match[0].includes("Tj")) {
        const raw = match[0].match(/\(([\s\S]*)\)\s*Tj/);
        if (raw?.[1]) {
          tokens.push(decodePdfString(raw[1]).trim());
        }
        continue;
      }

      const arrayStrings = [...match[1].matchAll(/\((?:\\.|[^\\)])*\)/g)];
      const text = arrayStrings
        .map((part) => decodePdfString(part[0].slice(1, -1)).trim())
        .filter(Boolean)
        .join(" ");

      if (text) {
        tokens.push(text);
      }
    }
  }

  return tokens.filter(Boolean);
}

async function tryPdftotext(buffer) {
  const tempDir = await mkdtemp(path.join(os.tmpdir(), "nba-pdf-"));
  const pdfPath = path.join(tempDir, "report.pdf");

  try {
    await writeFile(pdfPath, buffer);
    const { stdout } = await execFileAsync("pdftotext", ["-layout", pdfPath, "-"]);
    return stdout
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
}

export async function extractPdfTokens(buffer) {
  try {
    const tokens = await tryPdftotext(buffer);
    if (tokens.length) {
      return tokens;
    }
  } catch {
    // Fall through to the built-in parser.
  }

  const binary = buffer.toString("latin1");
  const tokens = [];
  const streamPattern = /<<(.*?)>>\s*stream\r?\n([\s\S]*?)\r?\nendstream/gs;

  for (const [, dictionary, stream] of binary.matchAll(streamPattern)) {
    let content;

    try {
      content = /FlateDecode/.test(dictionary)
        ? inflateSync(Buffer.from(stream, "latin1")).toString("latin1")
        : Buffer.from(stream, "latin1").toString("latin1");
    } catch {
      continue;
    }

    tokens.push(...extractTokensFromContent(content));
  }

  return tokens;
}
