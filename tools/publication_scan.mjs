#!/usr/bin/env node
/**
 * Publication Security, Privacy & Data-Hygiene Gate for quant-ml-case-studies.
 *
 * Scans every file in the repository to verify:
 *   1. Zero machine-specific paths (Windows drive paths, /Users/, /home/, conda_envs).
 *   2. Zero personal usernames, non-noreply email addresses, or Hebrew path fragments.
 *   3. Zero API keys, tokens, or private keys.
 *   4. Zero raw market-data dumps (.parquet, .sqlite, .db, .env, .pt) or >10 MB GitHub-breaking notebooks.
 *   5. Valid JSON schema on all .ipynb notebooks, with static PNG visual coverage and no blocked <iframe> blobs.
 */
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(process.argv[2] || '.');
const SKIP_DIRS = new Set(['.git', '.venv', 'venv', 'node_modules', '__pycache__']);
const FORBIDDEN_EXT = new Set(['.parquet', '.feather', '.sqlite', '.db', '.pt', '.pth', '.ckpt', '.pkl']);
const TEXT_EXT = new Set(['.py', '.md', '.toml', '.json', '.yml', '.yaml', '.txt', '.ipynb', '.html', '.js', '.mjs', '.css']);

const PATTERNS = [
  ['windows_user_path', /\b[A-Za-z]:[\\/]+(?:Users|Documents|Desktop|conda_envs)[^\s"'<>,;]*/g],
  ['unix_home_path', /(?<!https?:)\/(?:Users|home)\/[A-Za-z0-9_.-]+/g],
  ['conda_env_path', /conda_envs|anaconda3[\\/]/gi],
  ['personal_email', /[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com|example\.(?:com|org))[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g],
  ['secret_token', /ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----/g],
  ['hebrew_text_leak', /[\u0590-\u05FF]/g],
];

const findings = [];
const nbSummary = [];

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    const rel = path.relative(ROOT, full).replace(/\\/g, '/');
    if (entry.isDirectory()) {
      walk(full);
      continue;
    }
    if (entry.name === '.env' || FORBIDDEN_EXT.has(path.extname(entry.name).toLowerCase())) {
      findings.push({ file: rel, kind: 'forbidden_file_type', detail: entry.name });
      continue;
    }
    const sizeBytes = fs.statSync(full).size;
    if (sizeBytes > 9_500_000) {
      findings.push({ file: rel, kind: 'oversized_file_gt_9_5mb', detail: `${Math.round(sizeBytes / 1024)} KB` });
    }
    const ext = path.extname(entry.name).toLowerCase();
    if (!TEXT_EXT.has(ext) || rel === 'tools/publication_scan.mjs') continue;

    const text = fs.readFileSync(full, 'utf8');
    for (const [kind, rx] of PATTERNS) {
      const matches = text.match(rx);
      if (matches && matches.length > 0) {
        findings.push({ file: rel, kind, count: matches.length });
      }
    }

    if (ext === '.ipynb') {
      try {
        const nb = JSON.parse(text);
        const pngCount = (text.match(/"image\/png"/g) || []).length;
        const iframeCount = (text.match(/<iframe/gi) || []).length;
        if (iframeCount > 0) {
          findings.push({ file: rel, kind: 'blocked_iframe_in_notebook', count: iframeCount });
        }
        if (pngCount === 0) {
          findings.push({ file: rel, kind: 'no_static_png_in_notebook', count: 0 });
        }
        nbSummary.push({
          notebook: rel,
          sizeKB: Math.round(sizeBytes / 1024),
          cells: (nb.cells || []).length,
          pngFigures: pngCount,
        });
      } catch (err) {
        findings.push({ file: rel, kind: 'invalid_notebook_json', detail: err.message });
      }
    }
  }
}

walk(ROOT);

console.log(JSON.stringify({
  notebooks_checked: nbSummary.length,
  notebooks: nbSummary,
  findings_count: findings.length,
  findings,
}, null, 2));

process.exit(findings.length > 0 ? 1 : 0);
