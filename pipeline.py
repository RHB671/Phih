"""End-to-end phishing-email pipeline: parse -> analyze -> checks -> score.

Stages (eml.py / extract.py / checks.py / score.py):

  1. parse .eml/.mbox files into flat records    (eml.parse_eml_dir)
  2. attachments/URLs/OCR + NLP enrichment       (extract.analyze_record)
  3. URL/domain security checks                  (checks.check_record)
  4. weighted heuristic risk scoring             (score.score_record)

Stages 1-3 are delegated to checks.check_eml_dir (shared UboChecker
subprocess, per-run cert/reputation caches, graceful degradation); this module
adds scoring and JSON Lines output.

Usage:
    python pipeline.py [eml_dir] [--limit N] [--no-blocklists]
                       [--no-reputation] [--refresh-blocklists]
                       [--no-score] [--output results.jsonl]
"""

import argparse
import json
import os
import sys


def run_pipeline(eml_dir, limit=None, blocklists=True, reputation=True,
                 refresh_blocklists=False, score=True):
    """Yield fully enriched, scored records for every .eml under *eml_dir*."""
    from checks import check_eml_dir
    from score import score_record

    for record in check_eml_dir(
        eml_dir,
        limit=limit,
        blocklists=blocklists,
        reputation=reputation,
        refresh_blocklists=refresh_blocklists,
    ):
        if score:
            score_record(record)
        yield record


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "eml_dir", nargs="?", default="resources/phishing_pot/email",
        help="directory of .eml/.mbox files (default: %(default)s)",
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N emails")
    parser.add_argument("--no-blocklists", action="store_true",
                        help="skip uBO blocklist matching")
    parser.add_argument("--no-reputation", action="store_true",
                        help="skip domain reputation lookups")
    parser.add_argument("--refresh-blocklists", action="store_true",
                        help="re-download filter lists even when cached")
    parser.add_argument("--no-score", action="store_true",
                        help="skip the risk-scoring stage")
    parser.add_argument("--model-cache", default=None,
                        help="directory for cached Hugging Face model downloads")
    parser.add_argument("--offline", action="store_true",
                        help="load models from cache only, never download")
    parser.add_argument("-o", "--output", default=None,
                        help="write JSON Lines here (default: stdout)")
    args = parser.parse_args(argv)

    if args.model_cache:
        os.environ["PHIH_MODEL_CACHE"] = args.model_cache
    if args.offline:
        os.environ["PHIH_OFFLINE"] = "1"

    import contextlib

    if args.output:
        out_ctx = open(args.output, "w", encoding="utf-8")
    else:
        out_ctx = contextlib.nullcontext(sys.stdout)
    with out_ctx as out:
        for record in run_pipeline(
            args.eml_dir,
            limit=args.limit,
            blocklists=not args.no_blocklists,
            reputation=not args.no_reputation,
            refresh_blocklists=args.refresh_blocklists,
            score=not args.no_score,
        ):
            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    main()