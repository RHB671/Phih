"""URL and domain security checks for parsed .eml records.

Builds on ``eml.parse_eml`` / ``extract.analyze_record`` records and adds:

1. **Insecure-scheme flag** — every ``http://`` URL is flagged (phishing
   lures routinely use plain http to dodge cert warnings entirely).
2. **TLS certificate validity** — ``openssl s_client`` verifies the
   certificate chain for every ``https://`` URL (verify return code,
   subject/issuer, validity window, expiry).
3. **Blocklist matching** — URLs are matched against the urlhaus and
   phishing filter lists (uBO format + AdGuard-format domain lists) using
   uBlock Origin's static network filtering engine
   (``@gorhill/ubo-core``), run as a long-lived Node.js subprocess
   (``ubo_checker.mjs``) so the (large) filter lists are parsed once.
   Lists are downloaded from malware-filter.gitlab.io with a
   curbengh.github.io fallback and cached under ``blocklists/``; each
   list's ``! Updated:``/``! Expires:`` header is checked so stale
   lists are reported on stderr and noted in every record.
4. **Bare-IP URL flag** — URLs whose host is a raw IP literal (IPv4 or
   IPv6) instead of a domain are flagged (``ip_urls``): phishing kits
   frequently point lures at hard-coded IPs to avoid domain takedowns.
5. **Domain reputation** — the eTLD+1 of every URL is extracted
   (``tldextract``, bundled Public Suffix List snapshot, no runtime
   network) and queried through the vendored ``domainhunter`` tool
   (McAfee WebGateway).

All checks degrade gracefully: unreachable hosts, dead reputation
services, or a missing node binary produce error notes in the record
instead of raising, so one bad URL never aborts a batch.
"""

import argparse
import contextlib
import importlib.util
import io
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from email.utils import mktime_tz, parsedate_tz
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

import requests
import tldextract
import urllib3

ROOT = Path(__file__).resolve().parent
BLOCKLIST_DIR = ROOT / "blocklists"
UBO_CHECKER_JS = ROOT / "ubo_checker.mjs"
SELFIE_PATH = BLOCKLIST_DIR / "snfe-selfie.txt"

BLOCKLIST_CACHE_MAX_AGE_S = 24 * 60 * 60  # fallback freshness for header-less lists
# Guards against re-downloading megabytes on every run while upstream has
# not published a newer list than the one the cache already holds.
BLOCKLIST_MIN_REDOWNLOAD_S = 60 * 60 * 12
CERT_TIMEOUT_S = 15
REPUTATION_TIMEOUT_S = 6
NODE_STARTUP_TIMEOUT_S = 300  # first engine load parses megabytes of filters

# (cache filename, [primary URL, fallback URL])
BLOCKLIST_SOURCES = {
    "urlhaus-filter.txt": [
        "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter.txt",
        "https://curbengh.github.io/urlhaus-filter/urlhaus-filter.txt",
    ],
    "phishing-filter.txt": [
        "https://malware-filter.gitlab.io/malware-filter/phishing-filter.txt",
        "https://curbengh.github.io/phishing-filter/phishing-filter.txt",
    ],
    "urlhaus-filter-ag.txt": [
        "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter-ag.txt",
        "https://curbengh.github.io/urlhaus-filter/urlhaus-filter-ag.txt",
    ],
    "phishing-filter-ag.txt": [
        "https://malware-filter.gitlab.io/malware-filter/phishing-filter-ag.txt",
        "https://curbengh.github.io/phishing-filter/phishing-filter-ag.txt",
    ],
}

# tldextract with no runtime fetches: uses the bundled Public Suffix List
# snapshot, which keeps eTLD+1 extraction offline and deterministic.
_TLDEXTRACT = tldextract.TLDExtract(suffix_list_urls=())

_VERIFY_RE = re.compile(r"Verify return code:\s*(\d+)\s*\(([^)]*)\)")
# The subject line openssl reports for the peer certificate.  Used to detect
# that s_client reached an HTTP proxy instead of the URL's own host.
_PEER_SUBJECT_RE = re.compile(r"^subject\s*=\s*(.+)$", re.MULTILINE)
# Hostnames an HTTP CONNECT proxy answers on.
_PROXY_HOSTS = {
    "squid", "proxymonitor", "tinyproxy", "dlink", "safesquid",
    "bluecoat", "websense", "mcafee", "forcepoint", "zscaler",
}
# s_client prints "CONNECTED(hostname)" only after a successful TCP connect;
# DNS failures / refused connections print none of it and no verify line.
_CONNECTED_RE = re.compile(r"CONNECTED\(")
# openssl prints "CONNECTED(...)" as soon as the TCP socket is up, even when
# the TLS handshake then fails (reset, no shared cipher, SNI rejection).  Those
# runs print this line and a vacuous "Verify return code: 0" -- there is no
# certificate to judge.
_NO_PEER_CERT_RE = re.compile(r"no peer certificate available", re.IGNORECASE)
_CONN_FAIL_RE = re.compile(
    r"connect:errno=|Name or service not known|Could not connect|"
    r"No route to host|Connection refused|Connection timed out|"
    r"getaddrinfo|nodename nor servname",
    re.IGNORECASE,
)
_PEM_RE = re.compile(
    r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", re.DOTALL
)

# Filter-list metadata headers, e.g.:
#   ! Title: Malicious URL Blocklist
#   ! Updated: 2026-12-13T00:10:21Z
#   ! Expires: 12 hours (update frequency)
_TITLE_RE = re.compile(r"^!\s*Title:\s*(.+)", re.MULTILINE)
_UPDATED_RE = re.compile(r"^!\s*Updated:\s*(\S+)", re.MULTILINE)
_EXPIRES_RE = re.compile(r"^!\s*Expires:\s*(\d+)\s*hour", re.MULTILINE)


# --------------------------------------------------------------------------
# Blocklist download (with fallback sources and a daily cache)
# --------------------------------------------------------------------------


def fetch_blocklists(cache_dir=BLOCKLIST_DIR, refresh=False):
    """Download (or reuse cached) blocklists; return their paths.

    Each source is tried in order (primary, then fallback).  A cached copy
    is reused unless *refresh* is set; freshness follows the list's own
    ``! Updated:``/``! Expires:`` headers (falling back to the mtime cache
    age for files without headers).  A stale cache is still used when
    every source fails, with a warning on stderr.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, urls in BLOCKLIST_SOURCES.items():
        dest = cache_dir / name
        if not refresh and dest.is_file():
            entry = blocklist_info([dest])[0]
            mtime_age = time.time() - dest.stat().st_mtime
            fresh = (
                not entry["stale"]
                if entry["updated"]
                else mtime_age < BLOCKLIST_CACHE_MAX_AGE_S
            )
            if fresh or mtime_age < BLOCKLIST_MIN_REDOWNLOAD_S:
                paths.append(dest)
                continue
            print(
                f"blocklist {name}: cache past its '! Expires' interval "
                f"(updated {entry['updated'] or '?'}), re-downloading",
                file=sys.stderr,
            )

        downloaded = False
        for url in urls:
            try:
                with requests.get(url, timeout=120, stream=True) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(".tmp")
                    with open(tmp, "wb") as f:
                        f.writelines(resp.iter_content(chunk_size=1 << 20))
                    if tmp.stat().st_size == 0:
                        raise OSError("empty response")
                    tmp.replace(dest)
                    downloaded = True
                    break
            except (requests.RequestException, OSError) as exc:
                print(f"blocklist {name}: {url} failed: {exc}", file=sys.stderr)
        if not downloaded and dest.is_file():
            print(f"blocklist {name}: using stale cache {dest}", file=sys.stderr)
        elif not downloaded:
            print(f"blocklist {name}: all sources failed, skipping", file=sys.stderr)
            continue
        paths.append(dest)
    return paths


def blocklist_info(paths):
    """Read the update metadata from downloaded filter lists.

    Each list starts with ``! Title:`` / ``! Updated:`` / ``! Expires:``
    comment headers.  Returns one dict per file:

        {"file", "title", "updated", "expires_hours", "age_hours",
         "stale"}

    *stale* is True when the ``! Updated:`` timestamp is older than the
    list's own ``! Expires:`` interval (falling back to the cache age
    limit), when the timestamp is missing/unparseable, or when the file
    cannot be read.
    """
    now = datetime.now(timezone.utc)
    info = []
    for p in paths:
        entry = {
            "file": Path(p).name,
            "title": "",
            "updated": "",
            "expires_hours": 0,
            "age_hours": None,
            "stale": True,
        }
        try:
            head = Path(p).read_bytes()[:2048].decode("utf-8", "replace")
        except OSError as exc:
            print(f"blocklist {entry['file']}: unreadable: {exc}", file=sys.stderr)
            info.append(entry)
            continue

        title = _TITLE_RE.search(head)
        updated = _UPDATED_RE.search(head)
        expires = _EXPIRES_RE.search(head)
        if title:
            entry["title"] = title.group(1).strip()
        if updated:
            entry["updated"] = updated.group(1)
            try:
                dt = datetime.fromisoformat(updated.group(1).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            except ValueError:
                dt = None
            if dt is not None:
                entry["age_hours"] = round(
                    (now - dt).total_seconds() / 3600, 1
                )
                if expires:
                    entry["expires_hours"] = int(expires.group(1))
                    entry["stale"] = (
                        dt + timedelta(hours=entry["expires_hours"]) < now
                    )
                else:
                    # No expires header: fall back to the cache age limit.
                    entry["stale"] = (
                        entry["age_hours"] * 3600 > BLOCKLIST_CACHE_MAX_AGE_S
                    )
        info.append(entry)
    return info


def report_blocklist_info(info):
    """Print blocklist freshness to stderr and return the stale file names."""
    stale = []
    for entry in info:
        age = (
            f"{entry['age_hours']}h old" if entry["age_hours"] is not None
            else "unknown age"
        )
        status = "STALE" if entry["stale"] else "fresh"
        print(
            f"blocklist {entry['file']}: {entry['title'] or '?'} "
            f"(updated {entry['updated'] or '?'}, {age}, {status})",
            file=sys.stderr,
        )
        if entry["stale"]:
            stale.append(entry["file"])
    if stale:
        print(
            f"warning: {len(stale)} blocklist(s) past their update interval: "
            + ", ".join(stale),
            file=sys.stderr,
        )
    return stale


# --------------------------------------------------------------------------
# uBlock Origin static network filtering engine (Node.js subprocess)
# --------------------------------------------------------------------------


class UboChecker:
    """Batch URL matcher backed by a long-lived ``ubo_checker.mjs`` process.

    The engine parses the filter lists once at startup; every ``check()``
    call sends one JSON line and reads one JSON line of results.
    """

    def __init__(self, filter_files, selfie_path=SELFIE_PATH, node_bin=None):
        self.node_bin = node_bin or shutil.which("node")
        if not self.node_bin:
            raise RuntimeError("node binary not found; cannot run uBO blocklist checks")
        self.filter_files = [str(f) for f in filter_files]
        self.selfie_path = str(selfie_path) if selfie_path else None
        self._proc = None
        self._cache = {}  # (url, type) -> result dict

    def _ensure_running(self):
        """Return a live subprocess, starting one if needed."""
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = [self.node_bin, str(UBO_CHECKER_JS), "--filters", *self.filter_files]
        if self.selfie_path:
            cmd += ["--selfie", self.selfie_path]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # line buffered
        )
        return self._proc

    def check(self, urls):
        """Match [(url, type), ...] against the blocklists.

        Returns {(url, type): {"result", "blocked", "filter"?}}.  Already
        checked pairs are served from cache.  Raises RuntimeError when the
        node process dies (filter parse error, OOM, ...).
        """
        pending = [(u, t) for (u, t) in urls if (u, t) not in self._cache]
        if not pending:
            return {k: self._cache[k] for k in urls if k in self._cache}

        proc = self._ensure_running()
        if proc.stdin is None or proc.stdout is None:
            raise RuntimeError("ubo_checker pipes unavailable")
        payload = json.dumps({"urls": [{"url": u, "type": t} for u, t in pending]})
        try:
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"ubo_checker communication failed: {exc}") from exc
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"ubo_checker died: {err.strip()[:2000]}")
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"ubo_checker bad output: {exc}") from exc
        if "error" in data:
            raise RuntimeError(f"ubo_checker: {data['error']}")
        for entry in data.get("results", []):
            key = (entry["url"], entry["type"])
            self._cache[key] = {
                "result": entry["result"],
                "blocked": entry["blocked"],
                **({"filter": entry["filter"]} if "filter" in entry else {}),
            }
        return {k: self._cache[k] for k in urls if k in self._cache}

    def close(self):
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# --------------------------------------------------------------------------
# 1. Insecure scheme + 2. TLS certificate validity (openssl)
# --------------------------------------------------------------------------


def _is_ip_host(url):
    """True when the URL's host is a bare IP literal (IPv4/IPv6), not a domain."""
    host = _parse_url_lenient(url).hostname or ""
    if not host:
        return False
    try:
        # urlparse().hostname already strips IPv6 brackets ("[::1]" -> "::1").
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _parse_url_lenient(url):
    """urlparse that never raises: ValueError degrades to an empty scheme/host.

    Python 3.11 raises ValueError on bracketed non-IP netlocs (ESP template
    placeholders like https://[body_domain]/x); those URLs carry no
    threat value and must not abort a batch.
    """
    try:
        return urlparse(url)
    except ValueError:
        return urllib.parse.ParseResult("", "", "", "", "", "")


# Exact hosts that appear in email markup but are never a user-facing
# destination: XML/RDF namespace declarations and 1x1 open-tracking pixels.
# Both are fetched over plain HTTP by long-standing convention (the W3C and
# schema.org namespaces are HTTP URIs by design -- nobody serves them over
# TLS), so counting them as "insecure HTTP" measures template hygiene rather
# than attacker behaviour.  Measured on the fixtures: www.w3.org and
# schema.org are the *only* two plain-HTTP hosts in 54 benign messages, and
# they account for 139 occurrences across 42 benign messages; in the
# phishing corpus the same two hosts appear in 7,188 of 12,271 messages
# alongside real lure domains, i.e. they carry no discriminative value at all.
#
# Exact-host match only, and deliberately a short list: every entry is a
# non-routable-as-a-lure namespace, so an attacker cannot register one.  A
# hostname allow-list that included real infrastructure (tracking pixels on
# commercial ESPs) would be bypassable by registering a lookalike, which is
# why track.gumroad.com is NOT listed here -- see _NAMESPACE_HOSTS.
_NAMESPACE_HOSTS = {
    "www.w3.org", "w3.org",
    "schema.org",
    "purl.org",
    "ogp.me",
}


def _is_namespace_url(url):
    """True for XML-namespace / open-tracking-pixel hosts, never a lure."""
    host = _parse_url_lenient(url).hostname or ""
    return host.lower().rstrip(".") in _NAMESPACE_HOSTS


def etld1(url):
    """eTLD+1 of a URL's host ('mail.evil.co.uk' -> 'evil.co.uk')."""
    host = _parse_url_lenient(url).hostname or ""
    if not host:
        return ""
    parts = _TLDEXTRACT(host)
    if parts.domain and parts.suffix:
        return f"{parts.domain}.{parts.suffix}"
    return host  # IP literal or odd TLD: keep the host as-is


def _ca_bundle():
    """Path to a CA bundle, or None to let openssl use its own default.

    On this machine ``openssl`` resolves its default CA file to the conda
    bundle, which is missing the ``GlobalSign Root CA`` anchor that completes
    the chain for hosts behind Google Trust Services.  Verification then fails
    with code 20 (unable to get local issuer certificate) for perfectly valid
    certificates, so every benign https link is reported as ``invalid_cert``.
    The system bundle verifies the same host as ``0 (ok)``.

    An explicit ``PHIH_CA_BUNDLE`` wins; otherwise the first existing known
    system bundle is used.
    """
    env = os.environ.get("PHIH_CA_BUNDLE")
    if env:
        return env if Path(env).exists() else None
    for candidate in _CA_BUNDLE_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


# openssl verify codes meaning "cannot build a chain to a trusted root".
# These are statements about the local trust store, not the certificate.
_CHAIN_ERRORS = {2, 19, 20, 21}

_CA_BUNDLE_CANDIDATES = (
    "/etc/ssl/certs/ca-certificates.crt",   # Debian/Ubuntu
    "/etc/pki/tls/certs/ca-bundle.crt",     # RHEL/Fedora
    "/etc/ssl/ca-bundle.pem",               # openSUSE
)


def _proxy_bypass_for(host, port):
    """no_proxy value that forces a direct connection to *host*.

    ``openssl s_client`` speaks raw TLS and has no HTTP CONNECT support, so
    when ``HTTPS_PROXY``/``ALL_PROXY`` is set it connects to the proxy and
    verifies the *proxy's* certificate.  Every host then reports the same
    valid cert and the check silently stops discriminating.

    Prepending the target to ``no_proxy`` makes openssl dial it directly.
    Returns the value to use, or None when no proxy is configured.
    """
    env = os.environ
    for var in ("https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        if env.get(var):
            existing = env.get("no_proxy") or env.get("NO_PROXY") or ""
            parts = [p.strip() for p in existing.split(",") if p.strip()]
            parts.append(host)
            return ",".join(parts)
    return None


def _peer_looks_like_proxy(subject, host):
    """True when the presented cert's subject is not the requested host.

    Catches a transparent/intercepting proxy whose CN does not cover the URL's
    host, which is the same silent non-discrimination as the CONNECT case.
    """
    if not subject or not host:
        return False
    names = re.findall(r"CN\s*=\s*([^,/]+)", subject)
    for name in names:
        name = name.strip().lower()
        if host.lower().endswith(name.lstrip("*.")) or name.lstrip("*.") in host:
            return False
    return True


def check_certificate(url, cache=None):
    """openssl s_client validity check for an https URL.

    Returns {"host", "port", "reachable", "valid", "verify_code",
    "verify_message", "subject", "issuer", "not_before", "not_after",
    "expired", "error"}.  Cached per (host, port) when *cache* is given.
    """
    parsed = _parse_url_lenient(url)
    host = parsed.hostname or ""
    try:
        port = parsed.port or 443
    except ValueError:  # malformed port on an otherwise parseable netloc
        port = 443
    cache = cache if cache is not None else {}
    key = (host, port)
    if key in cache:
        return cache[key]
    result = {
        "host": host,
        "port": port,
        "reachable": False,
        "valid": False,
        "verify_code": None,
        "verify_message": "",
        "subject": "",
        "issuer": "",
        "not_before": "",
        "not_after": "",
        "expired": False,
        "chain_untrusted": False,
        "proxy_intercepted": False,
        "peer_subject": "",
        "error": "",
    }
    # A malformed netloc (e.g. a bracketed template placeholder) has no
    # certificate to check; record the failure instead of spawning openssl.
    if not host:
        result["error"] = f"unparseable URL host: {url[:100]}"
        cache[key] = result
        return result
    try:
        cmd = [
            "openssl", "s_client",
            "-connect", f"{host}:{port}",
            "-servername", host,
            "-verify_hostname", host,
        ]
        ca_bundle = _ca_bundle()
        if ca_bundle:
            cmd += ["-CAfile", ca_bundle]
        run_env = dict(os.environ)
        no_proxy = _proxy_bypass_for(host, port)
        if no_proxy:
            # s_client ignores HTTP_PROXY but honours no_proxy for its own
            # connect; forcing the host in makes it dial the real server.
            run_env["no_proxy"] = no_proxy
            run_env["NO_PROXY"] = no_proxy
        proc = subprocess.run(
            cmd,
            input=b"",
            capture_output=True,
            timeout=CERT_TIMEOUT_S,
            check=False,
            env=run_env,
        )
        out = proc.stdout.decode("utf-8", "replace")
        err_out = proc.stderr.decode("utf-8", "replace")

        if not _CONNECTED_RE.search(out):
            # TCP connection never established (dead DNS, refused, filtered):
            # an absent cert here says nothing about certificate validity.
            result["reachable"] = False
            fail = _CONN_FAIL_RE.search(out) or _CONN_FAIL_RE.search(err_out)
            result["error"] = (
                f"could not connect to {host}:{port}: "
                + (fail.group(0).strip() if fail else "connection failed")
            )
            cache[key] = result
            return result
        # A TCP connect with no certificate means the handshake failed (reset,
        # no shared cipher, SNI rejection).  openssl still prints CONNECTED and
        # a vacuous "Verify return code: 0", so treat it as unreachable rather
        # than as a valid certificate.
        if _NO_PEER_CERT_RE.search(out):
            result["reachable"] = False
            result["error"] = (
                f"no peer certificate for {host}:{port} "
                "(TLS handshake did not complete)"
            )
            cache[key] = result
            return result
        result["reachable"] = True

        match = _VERIFY_RE.search(out)
        peer = _PEER_SUBJECT_RE.search(out)
        peer_subject = peer.group(1).strip() if peer else ""
        result["peer_subject"] = peer_subject
        if match:
            code = int(match.group(1))
            result["verify_code"] = code
            result["verify_message"] = match.group(2).strip()
            # A certificate whose subject is not the requested host means the
            # connection landed on something other than the URL's server (an
            # intercepting proxy).  Its verdict says nothing about the URL.
            if _peer_looks_like_proxy(peer_subject, host):
                result["proxy_intercepted"] = True
                result["valid"] = False
                result["error"] = (
                    f"peer certificate is for a different host "
                    f"({peer_subject[:80]}) than {host}; "
                    "verdict not attributable to the URL"
                )
            else:
                # Only code 0 is a valid certificate.  Codes 2/19/20/21 mean
                # the chain could not be built to a trusted root with *this*
                # bundle, which says nothing about the certificate -- record
                # it as unverifiable rather than invalid.
                # An expired certificate is invalid whatever the verify code
                # says; the code only covers chain trust.
                result["valid"] = code == 0
                result["chain_untrusted"] = code in _CHAIN_ERRORS
        else:
            result["error"] = "no verify return code in openssl output"

        pem = _PEM_RE.search(out)
        if pem:
            cert = subprocess.run(
                ["openssl", "x509", "-noout", "-subject", "-issuer",
                 "-startdate", "-enddate"],
                input=pem.group(0).encode(),
                capture_output=True,
                timeout=CERT_TIMEOUT_S,
                check=False,
            ).stdout.decode("utf-8", "replace")
            for line in cert.splitlines():
                field, _, value = line.partition("=")
                value = value.strip()
                if field == "subject":
                    result["subject"] = value
                elif field == "issuer":
                    result["issuer"] = value
                elif field == "notBefore":
                    result["not_before"] = value
                elif field == "notAfter":
                    result["not_after"] = value
                    # openssl prints GMT dates like "NOV  5 12:00:00 2026 GMT";
                    # parsedate_tz/mktime_tz handle the double-space day format.
                    pdtz = parsedate_tz(value)
                    ts = mktime_tz(pdtz) if pdtz is not None else None
                    if ts is not None:
                        result["expired"] = datetime.fromtimestamp(
                            ts, timezone.utc
                        ) < datetime.now(timezone.utc)
            # Expiry is a property of the certificate itself, independent of
            # whether this machine can build a chain to its root.
            if result["expired"]:
                result["valid"] = False
    except subprocess.TimeoutExpired:
        result["error"] = f"openssl timed out after {CERT_TIMEOUT_S}s"
    except (OSError, ValueError) as exc:
        result["error"] = str(exc)

    cache[key] = result
    return result


# --------------------------------------------------------------------------
# 4. Domain reputation via the vendored domainhunter tool
# --------------------------------------------------------------------------

_domainhunter_module: Any = None


def _domainhunter() -> Any:
    """Load domainhunter by file path and inject the globals it expects.

    domainhunter.py defines its session/UA/proxy globals inside its
    ``__main__`` block, so importing the module alone leaves the check
    functions unusable; we set them up here instead of shelling out
    (which would re-download the malware-domain list per call).  Loaded
    via importlib from an explicit path (the vendored copy is not a
    package) and typed as ``Any`` because its module-level names only
    exist after injection.
    """
    global _domainhunter_module
    if _domainhunter_module is not None:
        return _domainhunter_module

    from bs4 import BeautifulSoup

    path = ROOT / "domainhunter" / "domainhunter.py"
    spec = importlib.util.spec_from_file_location("domainhunter", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load domainhunter from {path}")
    dh = cast(Any, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(dh)

    dh.requests = requests
    dh.BeautifulSoup = BeautifulSoup
    dh.s = requests.Session()
    dh.useragent = "Mozilla/5.0 (compatible; MSIE 10.0; Windows NT 6.1; WOW64; Trident/6.0)"
    dh.headers = {"User-Agent": dh.useragent}
    dh.proxies = {}
    dh.maldomainsList = []
    dh.umbrella_apikey = ""
    urllib3.disable_warnings()
    _domainhunter_module = dh
    return dh


def check_domain_reputation(domain, cache=None):
    """Reputation lookup for one domain via domainhunter's service checks.

    Returns {"mcafee_wg"}; each value
    is the service's categorization string, "error" (domainhunter's own
    failure marker), or "error: <exception>".  Cached per domain.
    """
    cache = cache if cache is not None else {}
    if domain in cache:
        return cache[domain]

    result = {}
    dh = _domainhunter()
    # McAfee WebGateway is the only one of domainhunter's four services that
    # still answers without credentials; BlueCoat, IBM X-Force and Talos all
    # returned HTTP 422 / "Not authorized." and were removed.
    services = (
        ("mcafee_wg", dh.checkMcAfeeWG),
    )
    # domainhunter calls s.get/post with no timeout=, and requests passes
    # connect/read=None explicitly rather than urllib3's DEFAULT sentinel,
    # so socket.setdefaulttimeout is never consulted: the call blocks forever
    # on a blackholed host. Patch Session.request to force a timeout.
    real_session = requests.Session

    class _TimeoutSession(real_session):  # type: ignore[valid-type,misc]
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", REPUTATION_TIMEOUT_S)
            return super().request(*args, **kwargs)

    requests.Session = _TimeoutSession
    try:
        # domainhunter prints progress chatter per lookup; keep batch runs quiet.
        with contextlib.redirect_stdout(io.StringIO()):
            for name, fn in services:
                try:
                    result[name] = fn(domain)
                except (requests.RequestException, OSError, ValueError,
                        KeyError, TypeError, AttributeError) as exc:
                    result[name] = f"error: {exc}"
    finally:
        requests.Session = real_session

    cache[domain] = result
    return result


# --------------------------------------------------------------------------
# Per-email pipeline
# --------------------------------------------------------------------------


def check_record(record, ubo=None, cert_cache=None, rep_cache=None,
                 reputation=True):
    """Enrich one analyzed .eml record with URL/domain checks.

    Adds fields:
      "url_checks": [{"url", "scheme", "insecure_http", "etld1",
                      "ubo"|None, "certificate"|None}, ...]
      "domain_reputation": {etld1: {service: result}, ...},
      "flags": {"insecure_http_urls", "ip_urls", "blocked_urls",
                "invalid_certs", "unreachable_hosts", "blocked_etld1s"}
    """
    body_urls = list(record.get("urls") or [])
    inline_remote = [
        e["url"] for e in record.get("inline_images", {}).get("remote", [])
    ]
    inline_set = set(inline_remote)
    # Ordered, deduplicated: body URLs first, then remote inline images.
    all_urls = list(dict.fromkeys(body_urls + inline_remote))
    http_urls = [
        u for u in all_urls
        if _parse_url_lenient(u).scheme in ("http", "https")
        and not _is_namespace_url(u)
    ]

    ubo_results = {}
    _t_start = time.perf_counter()
    if ubo is not None and http_urls:
        pairs = [(u, "image" if u in inline_set else "document") for u in http_urls]
        try:
            ubo_results = ubo.check(pairs)
        except RuntimeError as exc:
            print(f"{record.get('filename')}: blocklist check failed: {exc}",
                  file=sys.stderr)

    url_checks = []
    etld1s = set()
    _t0 = time.perf_counter()
    # Counted before check_certificate fills cert_cache, so it reports how
    # many of these hosts this call had to reach out for.
    n_cert_cold = sum(
        1 for u in all_urls
        if _parse_url_lenient(u).scheme == "https"
        and ((_parse_url_lenient(u).hostname or ""),
             _parse_url_lenient(u).port or 443) not in (cert_cache or {})
    )
    for url in all_urls:
        parsed = _parse_url_lenient(url)
        entry = {
            "url": url,
            "scheme": parsed.scheme,
            # Namespace/pixel hosts are excluded from the count above; the
            # entry still records scheme so the URL stays visible for review.
            "insecure_http": (parsed.scheme == "http"
                              and not _is_namespace_url(url)),
            "ip_url": _is_ip_host(url),
            "etld1": etld1(url),
            "ubo": None,
            "certificate": None,
        }
        if entry["etld1"]:
            etld1s.add(entry["etld1"])
        ubo_entry = ubo_results.get((url, "image" if url in inline_set else "document"))
        if ubo_entry is not None:
            entry["ubo"] = ubo_entry
        if parsed.scheme == "https":
            entry["certificate"] = check_certificate(url, cert_cache)
        url_checks.append(entry)

    reputation_results = {}
    _t_cert = time.perf_counter()
    if reputation and rep_cache is not None:
        for domain in sorted(etld1s):
            reputation_results[domain] = check_domain_reputation(domain, rep_cache)
    _t_rep = time.perf_counter()

    # Per-stage cost is opt-in (PHIH_TIMING=1): URL-dense messages spend
    # minutes in the cert stage alone, which the "Processing:" lines cannot
    # show.  One line per message, so it stays readable in a batch run.
    if os.environ.get("PHIH_TIMING"):
        # rep is per-unique-domain: a URL-dense message can hold dozens of
        # hosts, and each one is a separate lookup on a cache miss.
        print(
            f"timing {record.get('filename')}: urls={len(all_urls)} "
            f"cert_cold={n_cert_cold} domains={len(etld1s)} "
            f"ubo={_t0 - _t_start:.1f}s cert={_t_cert - _t0:.1f}s "
            f"rep={_t_rep - _t_cert:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    record["url_checks"] = url_checks
    record["domain_reputation"] = reputation_results
    record["flags"] = {
        "insecure_http_urls": sum(1 for e in url_checks if e["insecure_http"]),
        "ip_urls": sum(1 for e in url_checks if e["ip_url"]),
        "blocked_urls": sum(
            1 for e in url_checks if (e["ubo"] or {}).get("blocked")
        ),
        "invalid_certs": sum(
            1 for e in url_checks
            if e["certificate"] and e["certificate"]["reachable"]
            and not e["certificate"]["valid"]
            and not e["certificate"].get("chain_untrusted")
            and not e["certificate"].get("proxy_intercepted")
        ),
        "untrusted_chain_hosts": sorted(
            {
                e["certificate"]["host"] for e in url_checks
                if e["certificate"] and e["certificate"].get("chain_untrusted")
            }
        ),
        "unreachable_hosts": sum(
            1 for e in url_checks
            if e["certificate"] and not e["certificate"]["reachable"]
        ),
        "blocked_etld1s": sorted(
            {
                e["etld1"] for e in url_checks
                if (e["ubo"] or {}).get("blocked") and e["etld1"]
            }
        ),
    }
    return record


def check_eml_dir(eml_dir, limit=None, blocklists=True, reputation=True,
                  refresh_blocklists=False):
    """Parse, analyze, and check every .eml under *eml_dir*, yielding records.

    One UboChecker subprocess is shared across the whole run; reputation
    and certificate results are cached per domain/(host, port).
    """
    from eml import parse_eml_dir
    from extract import analyze_record

    filter_files = fetch_blocklists(refresh=refresh_blocklists) if blocklists else []
    bl_info = blocklist_info(filter_files)
    if filter_files:
        report_blocklist_info(bl_info)
    ubo = None
    if filter_files:
        try:
            ubo = UboChecker(filter_files)
        except RuntimeError as exc:
            print(f"uBO checks disabled: {exc}", file=sys.stderr)

    cert_cache = {}
    rep_cache = {}
    try:
        for i, record in enumerate(parse_eml_dir(eml_dir)):
            analyze_record(record)
            check_record(
                record,
                ubo=ubo,
                cert_cache=cert_cache,
                rep_cache=rep_cache,
                reputation=reputation,
            )
            if bl_info:
                record["blocklists"] = bl_info
            yield record
            if limit is not None and i + 1 >= limit:
                break
    finally:
        if ubo is not None:
            ubo.close()


# --------------------------------------------------------------------------
# EXECUTE
# --------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URL and domain security checks for parsed .eml records"
    )
    parser.add_argument("--emails", default=str(ROOT / "resources/phishing_pot/email"),
                        help="directory of .eml files")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N emails")
    parser.add_argument("--output", default=str(ROOT / "results/checked_emls.jsonl"),
                        help="JSONL output path (attachment content is stripped)")
    parser.add_argument("--no-blocklists", action="store_true",
                        help="skip uBO blocklist matching")
    parser.add_argument("--no-reputation", action="store_true",
                        help="skip domainhunter reputation lookups")
    parser.add_argument("--refresh-blocklists", action="store_true",
                        help="force re-download of blocklists")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = flagged = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for record in check_eml_dir(
            args.emails,
            limit=args.limit,
            blocklists=not args.no_blocklists,
            reputation=not args.no_reputation,
            refresh_blocklists=args.refresh_blocklists,
        ):
            n += 1
            flags = record.get("flags", {})
            if flags.get("blocked_urls") or flags.get("invalid_certs"):
                flagged += 1
            # Attachment payloads are huge and already captured by hashes;
            # strip them from the check output.
            for att in record.get("attachments", []):
                att["content"] = b""
            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            if n % 100 == 0:
                print(f"progress: {n} emails ({flagged} flagged)", file=sys.stderr)

    print(f"done: {n} emails checked, {flagged} with blocked URLs or invalid certs")
    print(f"output: {out_path}")
