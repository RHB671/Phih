"""Parse .eml files, run the detection pipeline, and write results to CSV.

Each row is one .eml file plus every detection signal the pipeline produced:

1. **filename** – name of the .eml file
2. **date** – Date header normalized to ISO-8601 UTC (empty when the
       header is missing or unparseable)
3-15. **metadata columns** – from_address, from_display, subject,
       to, cc, bcc, reply_to, cc_display, spf_result, dkim_result,
       dkim_domain, dmarc_result, return_path
16. **body** – raw message body (plain text when available, else HTML)
17-21. **attachment columns** – count, filenames (semicolon-sep),
       mimetypes (semicolon-sep), content ids (semicolon-sep),
       sizes (semicolon-sep)
22-23. **error** – parse, decode, and attachment-extraction issues recorded
       for the email (empty when everything was readable) and **parse_mode** –
       which parser tier produced the record ("full", "lazy", or "stdlib")
24-25. **language**, **language_score** – langid's language ID for the
       body ("und" or empty when NLP was skipped/undetectable)
26. **processing_time_s** – wall-clock seconds for this email's network
       stage (checks + score).  Parse/analyze (the CPU-heavy half) runs in
       a process pool and is not included.
27-30. **risk_score**, **risk_verdict**, **risk_signals** (semicolon-sep
       signal names), **risk_reasons** (semicolon-sep "signal: detail")
31+. **one column per scoring signal** (the keys of score.WEIGHTS, e.g.
       blocked_url, dmarc_fail, hidden_text, phishing_intent): the
       signal's human-readable reason when it fired, empty otherwise.

Source files may be .eml (one message each) or .mbox (many messages, e.g.
a Gmail export used as the benign/negative class); an .mbox contributes one
row per message, named "<file>#<index>".

Detection runs the full pipeline per file -- parse + extract.analyze_record
(attachments/URLs/OCR/NLP) in a process pool, then checks.check_record
(blocklists, certs, reputation) and score.score_record in the main process
using one shared uBO blocklist subprocess and per-run certificate/
reputation caches, mirroring checks.check_eml_dir but scoped to the files
not yet in the CSV.  Workers print "Processing: <name>"; the main process
prints "Finished processing <name>" after the network stage.

Malformed emails are never raised: fast_mail_parser falls back from
"full" to "lazy" mode, then to the lenient stdlib email package, and
any decode or extraction failures are collected into the record's "error"
field.  Files that cannot be read at all are reported on stderr and skipped.

Already-parsed files (identified by filename in the existing CSV) are
skipped.  A CSV whose header predates the detection columns is rewritten
in place with the unified header (old rows keep empty detection cells),
so appends never misalign columns.
"""

import csv
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Email bodies can exceed the default CSV field limit (128 KiB).
csv.field_size_limit(10 * 1024 * 1024)

import fast_mail_parser

from checks import UboChecker, check_record, fetch_blocklists
from eml import EMAIL_DIR, parse_eml, parse_mbox
from extract import analyze_record
from score import WEIGHTS, score_record


def _natural_key(name):
    """Natural sort key so 2.eml comes before 10.eml."""
    return [int(c) if c.isdigit() else c.lower() for c in re.findall(r"\d+|\D+", name)]


def _analyze_one(path_str):
    """Worker: parse + analyze one .eml or .mbox (the CPU-heavy half).

    Returns (name, records, error) where *records* is a list -- an .mbox
    expands to one record per message, an .eml to exactly one.  Network-bound
    stages (blocklists, certificates, reputation) and scoring stay in the main
    process so the uBO subprocess and per-run caches are shared.
    """
    name = Path(path_str).name
    print(f"Processing: {name}", flush=True)
    try:
        if Path(path_str).suffix.lower() == ".mbox":
            records = list(parse_mbox(path_str))
        else:
            records = [parse_eml(path_str)]
        for record in records:
            analyze_record(record)
        return name, records, None
    except (fast_mail_parser.ParseError, OSError, ValueError) as exc:
        return name, [], f"{type(exc).__name__}: {exc}"


def _worker_init():
    """Pool initializer: load GLiNER + DistilBERT once per worker process.

    Without this, each worker loads the models lazily on its first analyzed
    email -- and since ProcessPoolExecutor keeps workers alive across tasks,
    that cost is paid once per worker either way, but paying it up front
    (before the first task is submitted) overlaps model loading across all
    workers instead of stalling whichever worker picks up the first email.
    """
    try:
        from nlp import warm
        warm()
    except Exception as exc:  # models are optional; analysis degrades gracefully
        print(f"model warm-up skipped: {exc}", file=sys.stderr, flush=True)


def _default_workers(count):
    """Worker count: min(cpu, count, 8).  More than 8 oversubscribes the
    torch/GiNER threads each worker already runs (4 threads each)."""
    return max(1, min(os.cpu_count() or 1, count, 8))


# Detection columns appended after the parse columns.  One column per
# scoring signal keeps every signal individually queryable in the CSV.
SIGNAL_COLUMNS = list(WEIGHTS)
RISK_COLUMNS = ["risk_score", "risk_verdict", "risk_signals", "risk_reasons"]


def to_csv(eml_dir: str | None = None, output_path: str = "parsed_emls.csv",
           *, limit: int | None = None, blocklists: bool = True,
           reputation: bool = True, refresh_blocklists: bool = False,
           score: bool = True) -> None:
    """Parse all .eml files in *eml_dir*, run detection, write (or append) a CSV.

    See the module docstring for the column layout.  *limit* caps the number
    of new files processed per run; *blocklists* / *reputation* / *score*
    toggle the corresponding pipeline stages; *refresh_blocklists*
    re-downloads filter lists even when cached.
    """
    eml_path = Path(eml_dir) if eml_dir else EMAIL_DIR
    if not eml_path.is_dir():
        raise FileNotFoundError(f"eml directory not found: {eml_dir}")

    fieldnames = [
        "filename",
        "date",
        "from_address",
        "from_display",
        "subject",
        "to",
        "cc",
        "bcc",
        "reply_to",
        "cc_display",
        "spf_result",
        "dkim_result",
        "dkim_domain",
        "dmarc_result",
        "return_path",
        "body",
        "attachment_count",
        "attachment_filenames",
        "attachment_mimetypes",
        "attachment_content_ids",
        "attachment_sizes",
        "error",
        "parse_mode",
        "language",
        "language_score",
        "processing_time_s",
    ] + RISK_COLUMNS + SIGNAL_COLUMNS

    write_header = not os.path.isfile(output_path)

    # Determine which filenames are already in the CSV, and migrate a
    # pre-detection-columns header so old and new rows stay aligned.
    existing_filenames: set[str] = set()
    if not write_header:
        with open(output_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields = reader.fieldnames or []
            existing_filenames = {
                row["filename"] for row in reader if row["filename"]
            }
        if set(old_fields) != set(fieldnames):
            print(
                f"warning: {output_path} predates detection columns; "
                "rewriting header in place (old rows keep empty detection cells)",
                file=sys.stderr,
            )
            with open(output_path, newline="", encoding="utf-8") as f:
                old_rows = list(csv.DictReader(f))
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames,
                                        extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)

    # Collect new .eml and .mbox files to parse (natural sort for correct
    # numeric ordering).  An .mbox contributes one row per message, named
    # "<file>#<index>", so it is "new" only when none of its messages are in
    # the CSV yet -- a re-run must not duplicate the whole mailbox.
    eml_files = sorted(
        list(eml_path.glob("*.eml")) + list(eml_path.glob("*.mbox")),
        key=lambda p: _natural_key(p.name),
    )

    def _is_new(path):
        if path.suffix.lower() == ".mbox":
            prefix = f"{path.name}#"
            return not any(f.startswith(prefix) for f in existing_filenames)
        return path.name not in existing_filenames

    new_eml_files = [f for f in eml_files if _is_new(f)]
    if limit is not None:
        new_eml_files = new_eml_files[:limit]

    if not new_eml_files:
        print("no new .eml/.mbox files to process", flush=True)
        return  # nothing new to do

    # One shared blocklist subprocess + per-run caches, mirroring
    # checks.check_eml_dir but scoped to the new files only.
    ubo = None
    if blocklists:
        filter_files = fetch_blocklists(refresh=refresh_blocklists)
        if filter_files:
            try:
                ubo = UboChecker(filter_files)
            except RuntimeError as exc:
                print(f"uBO checks disabled: {exc}", file=sys.stderr)
    cert_cache = {}
    rep_cache = {}

    results = []
    # Parse + analyze (the CPU-heavy half: OCR, GLiNER, DistilBERT) runs in a
    # process pool; blocklist/cert/reputation checks and scoring stay here so
    # the uBO subprocess and caches stay shared.  Each worker prints the
    # "Processing:" line (stdout is a pipe, so line-buffered prints interleave
    # safely); the main process prints "Finished processing" after the network
    # stage.  Results are re-sorted into input order before writing.
    workers = _default_workers(len(new_eml_files))
    try:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers,
                                     initializer=_worker_init) as pool:
                futures = {
                    pool.submit(_analyze_one, str(path)): path.name
                    for path in new_eml_files
                }
                for future in as_completed(futures):
                    name, records, error = future.result()
                    if not records or error is not None:
                        print(f"skipping {name}: {error}", file=sys.stderr)
                        continue
                    for record in records:
                        started = time.perf_counter()
                        check_record(
                            record,
                            ubo=ubo,
                            cert_cache=cert_cache,
                            rep_cache=rep_cache,
                            reputation=reputation,
                        )
                        if score:
                            score_record(record)
                        record["processing_time_s"] = round(
                            time.perf_counter() - started, 3)
                        results.append(record)
                    print(f"Finished processing {name}", flush=True)
        else:
            for eml_file in new_eml_files:
                name, records, error = _analyze_one(str(eml_file))
                if not records or error is not None:
                    print(f"skipping {eml_file}: {error}", file=sys.stderr)
                    continue
                for record in records:
                    started = time.perf_counter()
                    check_record(
                        record,
                        ubo=ubo,
                        cert_cache=cert_cache,
                        rep_cache=rep_cache,
                        reputation=reputation,
                    )
                    if score:
                        score_record(record)
                    record["processing_time_s"] = round(
                        time.perf_counter() - started, 3)
                    results.append(record)
                print(f"Finished processing {name}", flush=True)
    finally:
        if ubo is not None:
            ubo.close()
    results.sort(key=lambda r: _natural_key(r.get("filename") or ""))

    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for r in results:
            atts = r["attachments"]
            filenames_list = []
            mimetypes_list = []
            content_ids_list = []
            sizes_list = []
            for a in atts:
                filenames_list.append(a["filename"] or "")
                mimetypes_list.append(a["mimetype"] or "")
                content_ids_list.append(a["content_id"] or "")
                sizes_list.append(str(len(a.get("content") or b"")))

            # Per-signal columns: value is the signal's reason when it
            # fired ("name: detail" in risk.reasons), empty otherwise.
            risk = r.get("risk") or {}
            reasons = risk.get("reasons") or []
            details = {}
            for reason in reasons:
                name, _, rest = reason.partition(": ")
                details[name] = rest

            writer.writerow({
                "filename": r["filename"],
                "date": r.get("date") or "",
                "from_address": r["from_address"],
                "from_display": r["from_display"],
                "subject": r["subject"],
                "to": "|".join(r["to"]),
                "cc": "|".join(r["cc"]),
                "bcc": "|".join(r["bcc"]),
                "reply_to": "|".join(r["reply_to"]),
                "cc_display": "|".join(r["cc_display"]),
                "spf_result": r["spf_result"] or "",
                "dkim_result": r["dkim_result"] or "",
                "dkim_domain": r["dkim_domain"] or "",
                "dmarc_result": r["dmarc_result"] or "",
                "return_path": r["return_path"] or "",
                "body": r["body"] or "",
                "attachment_count": len(atts),
                "attachment_filenames": ";".join(filenames_list),
                "attachment_mimetypes": ";".join(mimetypes_list),
                "attachment_content_ids": ";".join(content_ids_list),
                "attachment_sizes": ";".join(sizes_list),
                "error": r["error"] or "",
                "parse_mode": r["parse_mode"] or "",
                "language": (r.get("nlp") or {}).get("language", "") or "",
                "language_score": (r.get("nlp") or {}).get("language_score", ""),
                "processing_time_s": r.get("processing_time_s", ""),
                "risk_score": risk.get("score", ""),
                "risk_verdict": risk.get("verdict", ""),
                "risk_signals": ";".join(risk.get("signals") or []),
                "risk_reasons": ";".join(reasons),
                **{name: details.get(name, "") for name in SIGNAL_COLUMNS},
            })

    total = sum(r.get("processing_time_s") or 0 for r in results)
    print(
        f"Processed {len(results)} email(s) in {total:.1f}s -> {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("eml_dir", nargs="?", default=None,
                        help="directory of .eml/.mbox files "
                             "(default: resources/phishing_pot/email)")
    parser.add_argument("-o", "--output", default="parsed_emls.csv",
                        help="CSV output path (default: %(default)s)")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N new .eml files")
    parser.add_argument("--no-blocklists", action="store_true",
                        help="skip uBO blocklist matching")
    parser.add_argument("--no-reputation", action="store_true",
                        help="skip domain reputation lookups")
    parser.add_argument("--no-score", action="store_true",
                        help="skip the risk-scoring stage")
    parser.add_argument("--model-cache", default=None,
                        help="directory for cached Hugging Face model downloads")
    parser.add_argument("--offline", action="store_true",
                        help="load models from cache only, never download")
    args = parser.parse_args()
    if args.model_cache:
        os.environ["PHIH_MODEL_CACHE"] = args.model_cache
    if args.offline:
        os.environ["PHIH_OFFLINE"] = "1"
    to_csv(
        args.eml_dir,
        args.output,
        limit=args.limit,
        blocklists=not args.no_blocklists,
        reputation=not args.no_reputation,
        score=not args.no_score,
    )
