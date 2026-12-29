/*******************************************************************************
 * ubo_checker.mjs — batch URL checker using uBlock Origin's static network
 * filtering engine (@gorhill/ubo-core), driven by checks.py over a
 * line-oriented stdin/stdout protocol.
 *
 * Usage:
 *   node ubo_checker.mjs --filters <file> [<file> ...] [--selfie <path>]
 *
 * The engine is created once and fed the filter lists once (the expensive
 * part), then serves batches:
 *
 *   stdin  (one JSON object per line):
 *     {"urls": [{"url": "https://x/y", "type": "document"}, ...]}
 *
 *   stdout (one JSON object per line):
 *     {"results": [{"url", "type", "result", "blocked", "filter"?}, ...]}
 *
 * "result": 0 = no filter matched, 1 = blocked, 2 = unblocked (exception).
 * "filter" is the raw text of the filter that decided the match, when any.
 ******************************************************************************/

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { StaticNetFilteringEngine } from '@gorhill/ubo-core';

// Emails have no real origin; a stable invalid origin keeps first-/third-party
// partitioning deterministic.
const DOC_ORIGIN = 'https://email.invalid/';

const SELFIE_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000; // same freshness rule as the ubo-core demo

function parseArgs(argv) {
    const opts = { filterFiles: [], selfie: null };
    for (let i = 0; i < argv.length; i += 1) {
        if (argv[i] === '--filters') {
            while (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {
                opts.filterFiles.push(argv[i + 1]);
                i += 1;
            }
        } else if (argv[i] === '--selfie') {
            opts.selfie = argv[i + 1];
            i += 1;
        }
    }
    return opts;
}

async function createEngine({ filterFiles, selfie }) {
    const snfe = await StaticNetFilteringEngine.create();

    // Reuse the compiled engine ("selfie") when it exists, is fresh, and is
    // newer than every filter file; otherwise parse the lists and re-serialize.
    if (selfie && fs.existsSync(selfie)) {
        const stat = fs.statSync(selfie);
        const newestFilter = filterFiles.reduce((acc, f) => {
            try {
                return Math.max(acc, fs.statSync(f).mtimeMs);
            } catch {
                return acc;
            }
        }, 0);
        if (Date.now() - stat.mtimeMs < SELFIE_MAX_AGE_MS && stat.mtimeMs >= newestFilter) {
            await snfe.deserialize(fs.readFileSync(selfie, 'utf8'));
            return snfe;
        }
    }
    await snfe.useLists(
        filterFiles.map((f) => ({
            name: path.basename(f),
            raw: fs.readFileSync(f, 'utf8'),
        }))
    );
    if (selfie) {
        fs.writeFileSync(selfie, await snfe.serialize());
    }
    return snfe;
}

async function main() {
    const { filterFiles, selfie } = parseArgs(process.argv.slice(2));
    if (filterFiles.length === 0) {
        throw new Error('usage: node ubo_checker.mjs --filters <file> [...] [--selfie <path>]');
    }
    const snfe = await createEngine({ filterFiles, selfie });

    const rl = readline.createInterface({ input: process.stdin, terminal: false });
    for await (const line of rl) {
        if (line.trim() === '') continue;
        let batch;
        try {
            batch = JSON.parse(line);
        } catch (err) {
            process.stdout.write(JSON.stringify({ error: `bad input line: ${err.message}` }) + '\n');
            continue;
        }
        const results = (batch.urls || []).map(({ url, type }) => {
            const t = type || 'document';
            const result = snfe.matchRequest({ originURL: DOC_ORIGIN, url, type: t });
            const entry = { url, type: t, result, blocked: result === 1 };
            if (result !== 0) {
                const log = snfe.toLogData();
                if (log && log.raw) entry.filter = log.raw;
            }
            return entry;
        });
        process.stdout.write(JSON.stringify({ results }) + '\n');
    }
}

main().catch((err) => {
    process.stderr.write(String((err && err.stack) || err));
    process.exit(1);
});