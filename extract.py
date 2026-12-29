"""Analysis pipeline for parsed .eml records: attachments, documents, URLs, OCR.

Built on top of ``eml.parse_eml`` records.  For each email:

1. Decoded attachments are written to a temp directory that is deleted
   immediately after the email is processed (per-email lifetime).
2. Document attachments (PDF/DOC/DOCX/PPT/PPTX) are mined for text and
   embedded images using pdfminer.six, PyMuPDF, python-docx, python-pptx,
   and antiword/catdoc for legacy .doc.
3. URLs are extracted from the email body with BeautifulSoup (HTML) or a
   regex fallback (plain text); inline images are split into local
   (Content-ID matched) and remote (http/https) lists, and remote inline
   image URLs are also added to the URL list for blocklist checking.
4. Image attachments and inline images are OCR'd (RapidOCR/ONNX for text,
   zxing-cpp for QR/barcode codes; both are pure pip installs with no
   system binaries, and failures degrade gracefully).
5. Every decoded attachment is hashed (SHA-256 + MD5 for VirusTotal
   lookup) and stored in a separate field.
6. Every attachment's real type is detected from its bytes with
   python-magic (libmagic) and compared against the MIME type reported
   by the email headers; mismatches are flagged (phishing lures routinely
   lie about content types).

All failures are collected into the record's fields ("error", per-item
"error") instead of raising, so one bad email never aborts a batch.
"""

import contextlib
import hashlib
import html as html_lib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import cv2
import docx
import magic
import numpy as np
import pptx
import pymupdf as fitz  # PyMuPDF
import zxingcpp
from bs4 import BeautifulSoup
from pdfminer.high_level import extract_text as pdfminer_extract_text
from rapidocr_onnxruntime import RapidOCR

log = logging.getLogger(__name__)

OCR_TIMEOUT_S = 60

# RapidOCR holds its ONNX models in memory; build once and reuse.
_RAPID_OCR = RapidOCR()

# libmagic detector: MIME-type output only.  Supports both python-magic
# (Magic(mime=True).from_buffer) and the ctypes-based file-magic package
# (detect_from_content().mime_type), whichever is installed.
try:
    _MAGIC = magic.Magic(mime=True)
except TypeError:  # file-magic: no mime kwarg; use its module-level API
    _MAGIC = None
# file-magic exposes detect_from_content at module level; python-magic does
# not, hence the getattr (which also keeps type checkers happy).
_MAGIC_DETECT = getattr(magic, "detect_from_content", None)


def _magic_mime(data):
    """MIME type of *data*; empty string when neither backend works."""
    if _MAGIC is not None:
        return _MAGIC.from_buffer(data)
    if _MAGIC_DETECT is None:
        return ""
    return _MAGIC_DETECT(data).mime_type

# MIME types / extensions treated as "documents" for text+image mining.
# Covers the attachment types from the MIME reference guide: PDF, ZIP,
# GZIP, Office Open XML (docx/xlsx/pptx), legacy Office, CSV, JSON.
DOC_MIMETYPES = {
    "application/pdf",
    "application/msword",
    "application/vnd.ms-word",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel",
    "application/x-ole-storage",  # legacy .doc/.ppt/.xls containers
    "application/zip",
    "application/gzip",
    "application/x-gzip",
    "text/csv",
    "application/json",
}
DOC_EXTENSIONS = {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
                  ".csv", ".json", ".zip", ".gz"}

IMAGE_MIMETYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/gif",
    "image/bmp",
    "image/webp",
    "image/tiff",
    "image/svg+xml",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif",
                    ".tiff", ".svg"}

_URL_RE = re.compile(r"https?://[^\s\"'<>()\[\]]+", re.IGNORECASE)
_JS_URL_RE = re.compile(r"""(?:https?://|www\.)[^\s"'`<>\\]+""", re.IGNORECASE)
_CID_REF_RE = re.compile(r"cid:([^\s\"'<>()]+)", re.IGNORECASE)
# Scheme-less hosts ("www.example.com/path", "example.com/path") as they
# appear in OCR'd text; only accepted when they look like a host (dot + TLD).
_BARE_HOST_RE = re.compile(
    r"\b(?:www\.)?[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)+(?:/[^\s\"'<>()\[\]]*)?",
    re.IGNORECASE,
)
_BARE_HOST_TLD_RE = re.compile(r"\.(?:com|net|org|br|info|biz|xyz|top|site|online|"
                              r"live|co|uk|us|ca|de|fr|es|it|nl|pl|ru|cn|jp|io|app|me|tv|cc)\b",
                              re.IGNORECASE)

# Sanitize filenames for the temp dir: keep it boring and safe.
_UNSAFE_CHARS = re.compile(r"[^\w.\-]+")


def _safe_name(name, fallback):
    name = _UNSAFE_CHARS.sub("_", (name or "").strip())[:120]
    return name or fallback


def _extension(filename, mimetype):
    ext = Path(filename or "").suffix.lower()
    if ext:
        return ext
    return {
        "application/pdf": ".pdf",
        "application/msword": ".doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.ms-powerpoint": ".ppt",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "application/vnd.ms-excel": ".xls",
        "application/x-ole-storage": ".doc",
        "application/zip": ".zip",
        "application/gzip": ".gz",
        "application/x-gzip": ".gz",
        "text/csv": ".csv",
        "application/json": ".json",
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/gif": ".gif",
        "image/svg+xml": ".svg",
    }.get((mimetype or "").lower(), "")


def _is_document(filename, mimetype):
    return _extension(filename, mimetype) in DOC_EXTENSIONS or (
        mimetype or ""
    ).lower() in DOC_MIMETYPES


def _is_image(filename, mimetype):
    return _extension(filename, mimetype) in IMAGE_EXTENSIONS or (
        mimetype or ""
    ).lower() in IMAGE_MIMETYPES


def detect_mimetype(data):
    """Real MIME type of *data* per libmagic, or "" on failure.

    Only the first 64 KiB are examined (libmagic's own window is smaller
    for most formats); this keeps large attachments cheap.
    """
    if not data:
        return ""
    try:
        return _magic_mime(data[:65536]) or ""
    except Exception as exc:  # libmagic errors are non-fatal
        log.debug("magic detection failed: %s", exc)
        return ""


def _kind_from_mimetype(mimetype):
    """'document' / 'image' / 'other' from a (detected or reported) MIME type."""
    mt = (mimetype or "").lower()
    if mt in DOC_MIMETYPES:
        return "document"
    if mt in IMAGE_MIMETYPES:
        return "image"
    return "other"


def _sniff_kind(data, info, detected_mimetype=""):
    """Classify attachment bytes as 'document', 'image', or 'other'.

    The detected (libmagic) MIME type wins over the header-reported one:
    phishing lures routinely mislabel content types.  Extension/mimetype
    of the report is only consulted when detection is unavailable.
    """
    if detected_mimetype:
        return _kind_from_mimetype(detected_mimetype)
    if _is_document(info["filename"], info["mimetype"]):
        return "document"
    if _is_image(info["filename"], info["mimetype"]):
        return "image"
    return "other"


def _mismatch_severity(detected, reported):
    """How suspicious a reported-vs-detected MIME mismatch is.

    Returns one of:
      "benign"    - same family, or reported type is a generic placeholder
                    (application/octet-stream, text/plain, binary/octet-stream,
                    empty).  Generic types just mean "sender didn't specify",
                    so a mismatch against them is expected, not deceptive.
      "suspicious"- both types are specific and belong to different families
                    (e.g. reported application/pdf, detected image/png).
                    Phishing lures do this to slip past attachment filters.
    """
    rep = (reported or "").lower()
    det = (detected or "").lower()
    if not rep or not det:
        return "benign"
    generic = rep in ("application/octet-stream", "binary/octet-stream",
                      "text/plain", "application/unknown", "application/x-empty")
    if generic:
        return "benign"
    rep_root, det_root = rep.split("/", 1)[0], det.split("/", 1)[0]
    if rep_root == det_root:
        return "benign"  # e.g. image/jpeg vs image/png
    return "suspicious"


def _decode_content(att):
    """Decoded bytes of an attachment record, or None when undecodable."""
    content = att.get("content")
    if isinstance(content, (bytes, bytearray)) and content:
        return bytes(content)
    return None


def hash_bytes(data):
    """SHA-256 and MD5 of *data* (VirusTotal accepts both)."""
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        # MD5 is only a VirusTotal lookup convention, never a security control.
        "md5": hashlib.md5(data, usedforsecurity=False).hexdigest(),
    }


# --------------------------------------------------------------------------
# 1. Write attachments to a per-email temp directory
# --------------------------------------------------------------------------


def write_attachments(record, out_dir):
    """Write every decodable attachment into *out_dir*.

    Returns a list of attachment-index -> info dicts:
    {"index", "path", "filename", "mimetype", "extension", "sha256", "md5",
     "hash", "error"} where "hash" is {"sha256": ..., "md5": ...}.
    Files are hashed while written (one pass, no second read).
    """
    written = []
    for i, att in enumerate(record.get("attachments", [])):
        info = {
            "index": i,
            "path": "",
            "filename": att.get("filename") or "",
            "mimetype": att.get("mimetype") or "",
            "extension": "",
            "sha256": "",
            "md5": "",
            "hash": {},
            "error": att.get("error") or "",
        }
        data = _decode_content(att)
        if data is None:
            if not info["error"]:
                info["error"] = "no decodable content"
            written.append(info)
            continue

        # Real type from the bytes, compared against the reported one.
        detected = detect_mimetype(data)
        info["detected_mimetype"] = detected
        reported = (info["mimetype"] or "").lower()
        mismatch = bool(detected and reported and detected != reported)
        info["mimetype_mismatch"] = mismatch
        # Only cross-family mismatches between two specific types are a
        # phishing signal; mismatches vs generic placeholders (octet-stream)
        # or within the same family (image/png vs image/jpeg) are benign.
        info["mimetype_mismatch_severity"] = (
            _mismatch_severity(detected, reported) if mismatch else ""
        )

        ext = _extension(att.get("filename"), att.get("mimetype"))
        info["extension"] = ext
        path = Path(out_dir) / f"{i:03d}_{_safe_name(att.get('filename'), 'attachment')}{ext}"
        try:
            path.write_bytes(data)
            info["path"] = str(path)
        except OSError as exc:
            info["error"] = f"write failed: {exc}"
            written.append(info)
            continue

        hashes = hash_bytes(data)
        info.update(hashes)
        info["hash"] = hashes
        written.append(info)
    return written


# --------------------------------------------------------------------------
# 2. Document text and image extraction
# --------------------------------------------------------------------------


# Labels introducing an attachment password, in the languages this corpus
# actually contains (pt/de/en/nl/fr).  Case-insensitive.  Generic words like
# "code"/"pin" are excluded on purpose: "QR code", "zip code" and "barcode"
# are common in ordinary mail and would only add failed authenticate() calls.
_PASSWORD_LABEL_RE = re.compile(
    r"senha|password|passwd|passphrase|kennwort|contrasena|contraseña"
    r"|passwort|parola|wachtwoord",
    re.IGNORECASE,
)

# A password candidate token: bounded so a run-on sentence cannot swallow the
# whole line as one "password".
_PASSWORD_TOKEN_RE = re.compile(r"[^\s,:;<>\"']{2,32}")

# Words that follow the label but are never the password ("Senha de acesso
# ao PDF: 123" -> "de acesso ao PDF" is lead-in, "123" is the secret).
_PASSWORD_LEADIN = {
    "de", "do", "da", "dos", "das", "the", "is", "for", "of", "to", "and",
    "ao", "os", "as", "em", "no", "na", "para", "with", "this", "that",
    "your", "here", "pdf", "file", "document", "doc", "access", "acesso",
    "abrir", "open", "unlock", "secret", "code", "codigo", "código",
    "e", "et", "le", "la", "les", "un", "une",
    "segura", "geheim", "pass", "word", "text", "arquivo", "ficheiro",
    "below", "above", "herein", "attached", "anexo",
}

# HTML tags/entities are not passwords; stripping them keeps markup out of
# the candidate list (body_html carries <strong>, &nbsp;, ...).
_HTML_TAG_RE = re.compile(r"<[^>]+>|&[a-zA-Z]+;|&#\d+;")


def password_candidates(*texts):
    """Plausible attachment passwords mentioned in *texts* (body/subject).

    Attackers who encrypt a lure PDF routinely print the password in the
    same message (sample-669: "Senha de acesso ao PDF: 123"), which turns
    the encryption from an evasion into a recoverable obstacle.  Returns
    candidates in order of appearance; the caller tries each against the
    document and keeps the first that unlocks it.

    Deliberately conservative: only tokens on the same line as a password
    label, with lead-in words and HTML stripped.  A false positive costs one
    failed authenticate() call, never a wrong extraction.
    """
    candidates = []
    for text in texts:
        if not text:
            continue
        for line in _HTML_TAG_RE.sub(" ", text).splitlines():
            if not _PASSWORD_LABEL_RE.search(line):
                continue
            # Tokens after the label on the same line, e.g.
            # "Senha de acesso ao PDF: 123" -> [de, acesso, ao, PDF, 123].
            tail = _PASSWORD_LABEL_RE.split(line)[-1]
            for token in _PASSWORD_TOKEN_RE.findall(tail):
                token = token.strip(" .!?")
                if len(token) < 2 or token.lower() in _PASSWORD_LEADIN:
                    continue
                if token not in candidates:
                    candidates.append(token)
    return candidates


def _pdf_is_encrypted(path_str):
    """True when the PDF at *path_str* requires a password (else False).

    Encryption is checked before extraction so the record can report an
    unreadable lure as a deliberate obstacle rather than as "no text found"
    -- the two look identical downstream otherwise.
    """
    try:
        with fitz.open(path_str) as doc:
            return bool(doc.needs_pass)
    except Exception as exc:  # unreadable/corrupt: not an encryption finding
        log.debug("encryption check failed for %s: %s", path_str, exc)
        return False


def _unlock_pdf(path_str, candidates, errors):
    """First password from *candidates* that opens the encrypted PDF, or "".

    Tries candidates with PyMuPDF's authenticate() (fast, no full parse).
    Returns "" when nothing works -- the caller then records the encryption
    as an unexplained obstacle instead of silently extracting nothing.
    """
    for candidate in candidates:
        try:
            doc = fitz.open(path_str)
        except Exception as exc:  # unreadable file: not a password problem
            log.debug("pymupdf open failed for %s: %s", path_str, exc)
            errors.append(f"pymupdf: {exc}")
            return ""
        try:
            if not doc.needs_pass:
                return ""  # not encrypted; no password needed
            if doc.authenticate(candidate):
                return candidate
        finally:
            doc.close()
    return ""


def _pdf_extract(path_str, errors, password=""):
    """(text, [image bytes], [uri]) from a PDF via pdfminer.six and PyMuPDF.

    The third element is the URIs of every link annotation in the document:
    image-only lures hide their destination in a /URI annotation that no
    text extractor or OCR ever sees ("CLIQUE AQUI" button -> phishing URL).

    *password* unlocks an encrypted lure (see _unlock_pdf); an encrypted
    document with no usable password yields empty output plus an error note
    rather than a crash, because encryption is the attacker's evasion and
    must stay visible in the record.

    Failures are appended to *errors* instead of propagating: corrupt
    phishing PDFs routinely break one extractor while the other still
    produces output.
    """
    text = ""
    images = []
    uris = []
    try:
        text = pdfminer_extract_text(path_str, password=password) or ""
    except Exception as exc:  # pdfminer raises its own hierarchy on corrupt
        # PDFs (PDFSyntaxError "No /Root object!", IndexError on broken
        # xrefs, ...); truncated lure PDFs are common, so catch everything.
        log.debug("pdfminer text failed for %s: %s", path_str, exc)
        errors.append(f"pdfminer text: {exc}")
    try:
        doc = fitz.open(path_str)
        if doc.needs_pass and (not password or not doc.authenticate(password)):
            errors.append("pdf: encrypted, no valid password")
            doc.close()
            return text, images, uris
        with doc:
            for page in doc:
                try:
                    for link in page.get_links():
                        uri = (link.get("uri") or "").strip()
                        if uri and uri not in uris:
                            uris.append(uri)
                except Exception as exc:  # malformed link annotations
                    log.debug("pymupdf link annotation failed: %s", exc)
                for img in page.get_images(full=True):
                    xref = img[0]
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        if pix.n - pix.alpha > 3:  # CMYK etc. -> convert to RGB
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        images.append(pix.tobytes("png"))
                    except Exception as exc:  # corrupt xref streams etc.
                        log.debug("pymupdf image xref %s failed: %s", xref, exc)
                        errors.append(f"pdf image (xref {xref}): {exc}")
    except Exception as exc:  # fitz.FileDataError and friends on truncated PDFs
        log.debug("pymupdf open failed for %s: %s", path_str, exc)
        errors.append(f"pymupdf: {exc}")
    return text, images, uris


def _docx_extract(path_str, errors):
    """(text, [image bytes]) from a .docx via python-docx (+ zipfile media)."""
    text_parts = []
    images = []
    try:
        document = docx.Document(path_str)
        for para in document.paragraphs:
            if para.text:
                text_parts.append(para.text)
        for table in document.tables:
            for row in table.rows:
                cells = [c.text for c in row.cells if c.text]
                if cells:
                    text_parts.append(" ".join(cells))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile,
            AttributeError, TypeError) as exc:
        log.debug("docx parse failed for %s: %s", path_str, exc)
        errors.append(f"docx: {exc}")
    # Embedded media (images, etc.) straight from the OOXML zip.
    try:
        with zipfile.ZipFile(path_str) as zf:
            for name in zf.namelist():
                if name.startswith("word/media/"):
                    images.append(zf.read(name))
    except zipfile.BadZipFile:
        pass
    return "\n".join(text_parts), images, []


def _pptx_extract(path_str, errors):
    """(text, [image bytes]) from a .pptx via python-pptx (+ zipfile media)."""
    text_parts = []
    images = []
    try:
        presentation = pptx.Presentation(path_str)
        for slide in presentation.slides:
            for shape in slide.shapes:
                # has_text_frame/text_frame are dynamic attrs with incomplete
                # type stubs; getattr keeps the type checker quiet and is
                # robust against shape subclasses lacking the attribute.
                text_frame = getattr(shape, "text_frame", None)
                if text_frame is None:
                    continue
                for para in text_frame.paragraphs:
                    t = "".join(run.text for run in para.runs)
                    if t:
                        text_parts.append(t)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile,
            AttributeError, TypeError) as exc:
        log.debug("pptx parse failed for %s: %s", path_str, exc)
        errors.append(f"pptx: {exc}")
    try:
        with zipfile.ZipFile(path_str) as zf:
            for name in zf.namelist():
                if name.startswith("ppt/media/"):
                    images.append(zf.read(name))
    except zipfile.BadZipFile:
        pass
    return "\n".join(text_parts), images, []


def _doc_extract(path_str, errors):
    """Text from a legacy .doc via antiword (fallback catdoc); no images."""
    for cmd in (["antiword", path_str], ["catdoc", path_str]):
        if not shutil.which(cmd[0]):
            continue
        try:
            out = subprocess.run(
                cmd, capture_output=True, timeout=OCR_TIMEOUT_S, check=False
            )
            if out.returncode == 0 and out.stdout:
                return out.stdout.decode("utf-8", "replace"), [], []
            errors.append(f"{cmd[0]}: exit {out.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{cmd[0]}: {exc}")
    return "", [], []


@contextlib.contextmanager
def _quiet_stderr():
    """Silence C-level stderr noise from PDF libraries on corrupt files.

    MuPDF (PyMuPDF) writes parse warnings directly to the C stdio stderr
    when a malformed PDF is opened; that output bypasses Python-level
    logging. Redirect fd 2 to /dev/null for the duration of the block.
    """
    sys.stderr.flush()
    saved_fd = os.dup(2)
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        sys.stderr.flush()


def extract_document(path_str, filename="", mimetype="", errors=None,
                     password=""):
    """Dispatch document text/image extraction by extension/mimetype.

    *errors* (optional list) receives non-fatal extraction failures.
    *password* unlocks an encrypted PDF (only PDF honours it today; an
    encrypted .docx/.pptx surfaces as an extraction error instead).
    """
    errors = errors if errors is not None else []
    ext = _extension(filename, mimetype) or Path(path_str).suffix.lower()
    with _quiet_stderr():
        if ext == ".pdf" or mimetype == "application/pdf":
            return _pdf_extract(path_str, errors, password)
        if ext == ".docx":
            return _docx_extract(path_str, errors)
        if ext == ".pptx":
            return _pptx_extract(path_str, errors)
        if ext in (".doc", ".ppt") or mimetype == "application/x-ole-storage":
            return _doc_extract(path_str, errors)
    return "", [], []


# --------------------------------------------------------------------------
# 3. URL extraction and inline images (BeautifulSoup / regex fallback)
# --------------------------------------------------------------------------

# Scheme + netloc holding a bracketed template placeholder ("[body_domain]",
# "[an_21]@bit.ly", "[n-3].host"): ESP merge-tag artefacts in bulk templates,
# not real destinations.  Python 3.11's urlparse raises ValueError on
# bracketed non-IP netlocs, and these URLs carry no threat value, so skip
# them.  The negative class excludes pure-hex/colon/dot content so genuine
# IPv6 literals (http://[::1]/x) are kept.
_PLACEHOLDER_URL_RE = re.compile(
    r"^[a-zA-Z][a-zA-Z0-9+.\-]*://(?:[^/?#@]*@)?\[(?![0-9A-Fa-f:.]*\])[^\]]*\]"
)


def _parse_url_lenient(url):
    """urlparse that never raises: ValueError degrades to scheme='' (host '')."""
    try:
        return urlparse(url)
    except ValueError:
        return urllib.parse.ParseResult("", "", "", "", "", "")


def extract_urls_and_inline_images(body):
    """Parse the body for URLs and inline images.

    Returns {"urls": [...ordered unique...],
             "inline_local": [{"cid": ...}, ...],
             "inline_remote": [{"url": ...}, ...]}.

    HTML bodies are parsed with BeautifulSoup (anchors, images, links,
    forms, script-embedded and bare-text URLs).  Plain-text bodies (and
    any HTML parse failure) fall back to a URL regex.  Remote inline-image
    URLs are merged into "urls" for blocklist checking.
    """
    result = {"urls": [], "inline_local": [], "inline_remote": []}
    body = body or ""
    if not body.strip():
        return result

    seen_urls = set()

    def add_url(url):
        url = (url or "").strip().rstrip(").,;>'\"")
        # Unescape HTML entities (e.g. &amp; in query strings).
        url = html_lib.unescape(url)
        if not url or url in seen_urls:
            return
        if _PLACEHOLDER_URL_RE.match(url):
            return  # template placeholder, not a real destination
        seen_urls.add(url)
        result["urls"].append(url)

    is_html = bool(re.search(r"<\s*(html|body|div|a|img|table|p)\b", body, re.IGNORECASE))

    if is_html and BeautifulSoup is not None:
        try:
            soup = BeautifulSoup(body, "lxml")
            # Attrs can be lists or multi-valued; coerce to a single string.
            def _attr(tag, name):
                val = tag.get(name)
                if isinstance(val, list):
                    val = " ".join(val)
                return str(val) if val is not None else ""

            for tag in soup.find_all(["a", "area", "link"]):
                href = _attr(tag, "href").strip()
                if href:
                    add_url(href)
            for tag in soup.find_all("form"):
                action = _attr(tag, "action").strip()
                if action:
                    add_url(action)
            for tag in soup.find_all("img", src=True):
                src = _attr(tag, "src").strip()
                if src.lower().startswith("cid:"):
                    cid = src[4:].strip("<> ")
                    if cid:
                        result["inline_local"].append({"cid": cid})
                elif re.match(r"(https?:)?//", src, re.IGNORECASE):
                    url = src if src.startswith("http") else "http:" + src
                    add_url(url)  # remote inline image -> also a blocklist candidate
                    result["inline_remote"].append({"url": url})
                # data: URIs and relative refs are neither blocklist URLs nor CID images
            for tag in soup.find_all("script"):
                if tag.string:
                    for m in _JS_URL_RE.finditer(tag.string):
                        add_url(m.group(0))
            # Any URL-shaped text left in the document (phishing lures often
            # paste bare URLs that are not hyperlinked).
            text = soup.get_text(" ")
            for m in _URL_RE.finditer(text):
                add_url(m.group(0))
            for m in _CID_REF_RE.finditer(body):
                # CSS/JS-referenced CIDs (background-image etc.)
                cid = m.group(1).strip("<> ")
                if cid and not any(e["cid"] == cid for e in result["inline_local"]):
                    result["inline_local"].append({"cid": cid})
        except (AssertionError, AttributeError, TypeError, ValueError, RecursionError) as exc:
            # Malformed HTML tripped the parser: fall back to regex extraction.
            log.debug("bs4 parse failed, using regex fallback: %s", exc)
            for m in _URL_RE.finditer(body):
                add_url(m.group(0))
            for m in _CID_REF_RE.finditer(body):
                result["inline_local"].append({"cid": m.group(1).strip("<> ")})
    else:
        for m in _URL_RE.finditer(body):
            add_url(m.group(0))
        for m in _CID_REF_RE.finditer(body):
            result["inline_local"].append({"cid": m.group(1).strip("<> ")})

    return result


# --------------------------------------------------------------------------
# 4. OCR (text via RapidOCR/ONNX; QR/barcodes via zxing-cpp)
# --------------------------------------------------------------------------


def _decode_image(data):
    """Decode raw image bytes to a BGR numpy array, or None on failure.

    Uses OpenCV (pure wheel, no PIL dependency).  Also upscales small
    images so OCR/barcode detectors get enough pixels.  OpenCV's C++
    layer raises cv2.error (not a Python subclass) on empty buffers and
    malformed data, so both failure modes are caught here.
    """
    if not data:
        return None
    try:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if arr is None:
        return None
    h, w = arr.shape[:2]
    if max(h, w) < 1000:
        scale = min(3, max(1, 1000 // max(h, w, 1)))
        arr = cv2.resize(arr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    return arr


def ocr_bytes(data, errors=None):
    """OCR raw image bytes: returns {"text": str, "codes": [str, ...]}.

    Text OCR uses RapidOCR (ONNX runtime: no system binaries, strong on
    non-Latin scripts common in phishing lures).  QR/barcode decoding uses
    zxing-cpp, which is more robust than zbar on damaged/low-contrast
    codes.  Failures are appended to *errors*; undecodable image data
    degrades gracefully instead of raising.
    """
    result = {"text": "", "codes": []}
    errors = errors if errors is not None else []

    arr = _decode_image(data)
    if arr is None:
        errors.append("ocr: image data could not be decoded")
        return result

    try:
        qr_results = zxingcpp.read_barcodes(arr)
        for r in qr_results:
            value = (r.text or "").strip()
            if value:
                result["codes"].append(f"{r.format}:{value}")
    except (RuntimeError, ValueError, OverflowError) as exc:
        errors.append(f"barcode decode: {exc}")

    try:
        ocr_result, _elapse = _RAPID_OCR(arr)
        if ocr_result:
            result["text"] = "\n".join(line[1] for line in ocr_result)
    except (RuntimeError, ValueError) as exc:
        errors.append(f"ocr text: {exc}")

    return result


# --------------------------------------------------------------------------
# Per-email pipeline
# --------------------------------------------------------------------------


# Link-annotation padding cap.  PDFs in this corpus carry ~150 invisible
# /URI annotations, one real lure buried among ~145 unrelated brand links
# (verified on sample-682/700/709).  Each URL costs one openssl cert check
# plus one reputation lookup, so the padding dominates runtime.  Degrade in
# two steps rather than dropping everything at once:
#   1. keep only URLs with a path ("https://x.com/a"), dropping bare hosts
#   2. if still over the cap, drop PDF links entirely and record an error
PDF_URL_CAP = 10


def _cap_doc_urls(uris, extract_errors, source):
    """Trim a PDF's link-annotation URLs to *PDF_URL_CAP* (see above).

    Returns the kept list.  Appends an extraction error when the fallback
    level is reached, so an over-padded attachment is visible as a parse
    limitation instead of silently losing its links.
    """
    if len(uris) <= PDF_URL_CAP:
        return list(uris)

    with_path = [u for u in uris if urlparse(u).path.strip("/")]
    if len(with_path) <= PDF_URL_CAP:
        return with_path

    extract_errors.append(
        f"{source}: too many URLs in PDF ({len(uris)} > {PDF_URL_CAP}); "
        "dropped all PDF links"
    )
    return []


def _urls_from_attachment_text(written):
    """URLs found in attachment doc_text and OCR text (ordered, unique).

    OCR text glues words together, so URLs are matched with the plain URL
    regex first (schemes anchor the match) and scheme-less hosts second
    (www./TLD-anchored, to avoid matching ordinary words).  Placeholder
    ESP template URLs are filtered the same way as body URLs.
    """
    texts = []
    for info in written:
        text = (info.get("doc_text") or "").strip()
        if text:
            texts.append(text)
        for ocr in info.get("doc_image_ocr") or []:
            text = (ocr.get("text") or "").strip()
            if text:
                texts.append(text)
        text = ((info.get("ocr") or {}).get("text") or "").strip()
        if text:
            texts.append(text)
    if not texts:
        return []
    out = []
    seen = set()
    for text in texts:
        for m in _URL_RE.finditer(text):
            url = m.group(0).strip().rstrip(").,;>'\"")
            if url and url not in seen and not _PLACEHOLDER_URL_RE.match(url):
                seen.add(url)
                out.append(url)
        for m in _BARE_HOST_RE.finditer(text):
            host = m.group(0).strip().rstrip(".,;)")
            if not _BARE_HOST_TLD_RE.search(host):
                continue
            url = "https://" + host
            if url not in seen and not _PLACEHOLDER_URL_RE.match(url):
                seen.add(url)
                out.append(url)
    return out


def _join_errors(*parts):
    """Join error strings/lists with "; " (None-safe, order-preserving).

    *parts* may hold strings and/or lists of strings, so callers can pass a
    record's existing "error" string alongside a list of new notes.
    """
    out = []
    for part in parts:
        if isinstance(part, (list, tuple)):
            out.extend(str(p) for p in part if p)
        elif part:
            out.append(str(part))
    return "; ".join(out)


def analyze_record(record):
    """Enrich one parsed .eml record in place and return it.

    Adds fields:
      attachments[i] gains: "detected_mimetype" (libmagic on the bytes),
        "mimetype_mismatch" (bool, detected != reported), "hash"
        {sha256, md5}, "doc_text", "doc_images" (count + extracted image
        paths are NOT kept beyond the run), "ocr" {text, codes}
      "urls": ordered unique URLs (incl. remote inline-image URLs)
      "pdf_links": [{"filename", "links": [all /URI annotations], "kept": [those
        that survived PDF_URL_CAP]}] per attachment carrying link annotations
      "inline_images": {"local": [{"cid", "matched": bool}], "remote": [{"url"}]}
      "extract_errors": list of per-item failure notes, also folded into the
        record's "error" string so downstream CSV/JSONL consumers see them
      "error": parse failures + extraction failures (the measurable category)

    Attachment files (and document-extracted images) live in a temp
    directory that is deleted as soon as this function returns.
    """
    extract_errors = []
    urls = []
    inline_local = []
    inline_remote = []

    tmp_dir = tempfile.mkdtemp(prefix="eml_extract_")
    try:
        written = write_attachments(record, tmp_dir)
        # Map Content-ID -> written file, for matching inline cid: references
        # to their MIME parts (even when the part failed to decode, the match
        # tells us the inline image exists in the message).
        cid_to_path = {}
        for att, info in zip(record.get("attachments", []), written):
            cid = (att.get("content_id") or "").strip("<>")
            if cid:
                cid_to_path[cid] = info

        # --- documents: text + images; images: OCR ---
        # Type comes from libmagic on the decoded bytes (detected at write
        # time): many phishing lures use extension-less or misleading
        # filenames ("ATT00002.bin", "BoHo Casino") and lie about MIME types.
        for info in written:
            path = info["path"]
            if not path:
                continue
            try:
                data = Path(path).read_bytes()
                kind = _sniff_kind(data, info, info.get("detected_mimetype", ""))
                if kind == "document":
                    # An encrypted lure PDF is the attacker's evasion, and the
                    # password is usually printed in the same message.  Mine it
                    # from body/subject, unlock, and only then extract -- a
                    # locked document otherwise yields no text, no images and
                    # no URLs, which reads as "innocent" to every later stage.
                    password = ""
                    if info.get("extension") == ".pdf" \
                            and _pdf_is_encrypted(path):
                        info["encrypted"] = True
                        password = _unlock_pdf(
                            path,
                            password_candidates(
                                record.get("body"),
                                record.get("body_html"),
                                record.get("subject"),
                            ),
                            extract_errors,
                        )
                        info["password_recovered"] = bool(password)
                    text, images, doc_uris = extract_document(
                        path, info["filename"], info["mimetype"], extract_errors,
                        password,
                    )
                    info["doc_text"] = text
                    info["doc_images_count"] = len(images)
                    kept = _cap_doc_urls(
                        doc_uris, extract_errors, info["filename"] or "attachment"
                    )
                    # Provenance for score.pdf_malicious_content: which links
                    # this PDF carries, and which survived the padding cap.
                    # The attachment file is deleted when analyze_record
                    # returns, so the attribution has to live on the record.
                    info["doc_links"] = list(doc_uris or [])
                    info["doc_links_kept"] = list(kept)
                    for uri in kept:
                        if uri not in urls:
                            urls.append(uri)
                    for img in images:
                        info.setdefault("doc_image_ocr", []).append(ocr_bytes(img, extract_errors))
                elif kind == "image":
                    info["ocr"] = ocr_bytes(data, extract_errors)
            except (OSError, ValueError) as exc:  # an extractor bug must never kill a batch
                extract_errors.append(f"{info['filename']}: {exc}")

        # --- body URLs and inline images ---
        # Prefer the HTML part: img src / href / cid: references only exist
        # there in multipart/alternative messages.  Plain-text bodies fall
        # back to the regex path inside extract_urls_and_inline_images.
        parsed = extract_urls_and_inline_images(
            record.get("body_html") or record.get("body")
        )
        # Append (do not reassign): attachment link-annotation URLs were
        # already merged into *urls* in the document loop above.
        for url in parsed["urls"]:
            if url not in urls:
                urls.append(url)
        inline_remote = parsed["inline_remote"]
        for entry in parsed["inline_local"]:
            cid = entry["cid"]
            part = cid_to_path.get(cid)
            matched = part is not None
            inline_local.append(
                {
                    "cid": cid,
                    "matched": matched,
                    "attachment_index": part["index"] if matched else None,
                    "decoded": bool(matched and part["path"]),
                }
            )
            # Only a genuinely missing part is an anomaly worth reporting;
            # a matched-but-undecodable part already has its error recorded
            # on the attachment itself.
            if not matched:
                extract_errors.append(f"inline image cid not found in parts: {cid}")

        # --- URLs mined from attachment text/OCR ---
        # Image-only lures hide their lure link inside the attachment image;
        # the body may carry no URLs at all.  Merge OCR/doc-text URLs into
        # the checked set so blocklist/cert/reputation/shortener checks run
        # on them (checks.check_record consumes record["urls"]).
        ocr_urls = _urls_from_attachment_text(written)
        if ocr_urls:
            for url in ocr_urls:
                if url not in urls:
                    urls.append(url)

        record["attachments_analysis"] = written
        record["hashes"] = {
            info["filename"] or f"attachment[{info['index']}]": info["hash"]
            for info in written
            if info["hash"]
        }
        record["urls"] = urls
        record["inline_images"] = {"local": inline_local, "remote": inline_remote}
        record["extract_errors"] = extract_errors
        # Fold extraction failures into the record's single "error" field so
        # they survive into the CSV.  Parse errors alone made an encrypted or
        # corrupt attachment look like a clean parse: sample-669 scored 0 with
        # an empty error cell while two extractors had actually failed.
        # Body-shape stats for the image-only-email / image-map-hotspot
        # signals: lures that ship one remote image with clickable <area>
        # hotspots carry no readable text at all.
        record["body_stats"] = {
            "plain_len": len(record.get("body") or ""),
            "html_len": len(record.get("body_html") or ""),
            "remote_images": len(inline_remote),
            "image_map_areas": len(
                re.findall(r"<area\b", record.get("body_html") or "", re.I)
            ),
        }

        # Cross-family MIME-type mismatches are phishing-relevant anomalies:
        # the headers claim one specific type, the bytes are another.
        # Mismatches against generic placeholders (octet-stream etc.) are
        # recorded on the attachment but not flagged as anomalies.
        for info in written:
            if info.get("mimetype_mismatch") and \
                    info.get("mimetype_mismatch_severity") == "suspicious":
                name = info["filename"] or f"attachment[{info['index']}]"
                extract_errors.append(
                    f"mimetype mismatch: reported {info['mimetype']!r}, "
                    f"detected {info['detected_mimetype']!r} ({name})"
                    )
        record["error"] = _join_errors(record.get("error"), extract_errors)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # per-email cleanup

    # NLP pass (language, entities, sentiment) runs after temp-dir cleanup;
    # it only needs the body text, never the attachment files.
    from nlp import analyze_record as analyze_nlp

    analyze_nlp(record)

    return record


def analyze_eml_dir(eml_dir):
    """Parse and analyze every .eml under *eml_dir*, yielding enriched records."""
    from eml import parse_eml_dir

    for record in parse_eml_dir(eml_dir):
        try:
            yield analyze_record(record)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Never abort a batch on one email; record and continue.
            errors = record.setdefault("extract_errors", [])
            errors.append(f"analysis: {exc}")
            record["error"] = _join_errors(record.get("error"), errors)
            yield record


if __name__ == "__main__":
    import json
    import sys

    from eml import EMAIL_DIR

    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    for i, record in enumerate(analyze_eml_dir(EMAIL_DIR)):
        if i >= limit:
            break
        print(json.dumps(record, ensure_ascii=False, default=str))
