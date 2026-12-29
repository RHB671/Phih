"""Parse .eml email files from resources/phishing_pot/email into flat records.

Uses fast_mail_parser (v0.10.0) to extract message fields:

    filename, from_address, from_display, subject, to, cc, bcc, reply_to,
    cc_display, spf_result, dkim_result, dkim_domain, dmarc_result,
    return_path, attachments (name + decoded content bytes), body

SPF / DKIM / DMARC values come from the Authentication-Results and
Received-SPF headers; attachment content is kept as decoded bytes (the
parsers already decode transfer encoding, so re-encoding to base64 and
decoding again downstream was pure waste).

Malformed messages are handled gracefully with a three-tier fallback:

1. fast_mail_parser "full" mode (fastest; fails on any undecodable part),
2. fast_mail_parser "lazy" mode (decodes each part on access, so one broken
   part no longer sinks the whole email),
3. the stdlib ``email`` package (very lenient about malformed base64) for
   the rare files where even lazy parsing fails.

Mbox files -- the format Gmail's "Export as mbox" produces, and the shape
of the benign/negative corpus -- are split with the stdlib ``mailbox``
module and each message pushed through the same chain, so mbox-derived and
.eml-derived records are identical in shape.  A message's "filename" is
"<mbox-file>#<index>" so it stays unique and traceable to its source.

Every record carries an "error" field (empty string when the parse was
pristine): decode failures encountered during fallback, and per-attachment
decode errors, are collected there instead of being raised.  Downstream
extraction failures are folded into the same field by
extract.analyze_record, so "error" is the single measurable category for
anything the pipeline could not read. Files that fail every tier are
skipped by parse_eml_dir with a warning on stderr instead of aborting.
"""

import binascii
import email
import mailbox
import re
import sys
from datetime import datetime, timedelta, timezone
from email import errors, policy, utils
from email.utils import parsedate_to_datetime
from pathlib import Path

import fast_mail_parser


# Non-RFC 5322 dates malformed senders sometimes emit: DD-MM-YYYY, MM/DD/YYYY,
# YYYY-MM-DD, with optional time and offset.  Tried only after the strict
# RFC 5322 parse fails.  Day-first before month-first (DD-MM-YYYY wins over
# MM-DD-YYYY when both are valid, e.g. "09-09-2022" is unambiguous).
_NON_RFC_DATE_RES = [
    # 09-09-2022 / 19-09-2022 15:07:46 +0200 / 2022.09.19
    re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?:[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(Z|[+-]\d{2}:?\d{2})?)?$"),
    # 2022-09-19 / 2022/09/19 15:07:46 +0200
    re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(Z|[+-]\d{2}:?\d{2})?)?$"),
]


def _non_rfc_datetime(text):
    """datetime from DD-MM-YYYY-style headers, or None."""
    for index, rx in enumerate(_NON_RFC_DATE_RES):
        m = rx.match(text)
        if not m:
            continue
        groups = m.groups()
        if index == 0:  # day-first: DD-MM-YYYY
            day, month, year = int(groups[0]), int(groups[1]), int(groups[2])
        else:           # year-first: YYYY-MM-DD
            year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
        hour = int(groups[3] or 0)
        minute = int(groups[4] or 0)
        second = int(groups[5] or 0)
        tz_part = groups[6]
        try:
            if tz_part:
                if tz_part == "Z":
                    tz = timezone.utc
                else:
                    sign = 1 if tz_part[0] == "+" else -1
                    digits = tz_part[1:].replace(":", "")
                    tz = timezone(sign * timedelta(hours=int(digits[:2]),
                                                    minutes=int(digits[2:] or 0)))
                return datetime(year, month, day, hour, minute, second, tzinfo=tz)
            return datetime(year, month, day, hour, minute, second)
        except ValueError:
            return None  # e.g. month 13, day 32
    return None


def _parse_date(value):
    """ISO-8601 UTC string for a Date header, '' when missing/unparseable.

    fast_mail_parser already normalizes ``mail.date`` to ISO format; this
    is the fallback for the stdlib tier and for headers it leaves raw.
    Malformed senders emit DD-MM-YYYY and similar; those are handled by
    _non_rfc_datetime after the strict RFC 5322 parse fails.
    Naive datetimes are assumed UTC (RFC 5322 requires an offset, but
    malformed messages omit it).
    """
    text = (value or "").strip()
    if not text:
        return ""
    dt = None
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        dt = None
    if dt is None:
        dt = _non_rfc_datetime(text)
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()

# Exception types the stdlib email package can raise while decoding
# malformed messages: header/content decoding errors, unknown charsets,
# corrupt base64/quoted-printable payloads, and malformed addresses.
_STDLIB_DECODE_ERRORS = (
    errors.MessageError,  # covers HeaderParseError, HeaderMissingError, ...
    LookupError,  # unknown charset labels (CodecRegistryError, ...)
    UnicodeError,  # undecodable bytes (covers UnicodeDecodeError)
    binascii.Error,  # corrupt base64/quoted-printable data
    ValueError,
)

EMAIL_DIR = Path("resources/phishing_pot/email")

FIELDS = [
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
    "attachments",
    "body",
    "body_html",
    "error",
    "parse_mode",
]


def _addresses(recipients):
    """Flatten PyAddress lists into 'Display Name <addr>' strings."""
    out = []
    for r in recipients or []:
        addr = (r.address or "").strip()
        display = (r.display_name or "").strip()
        if display and addr:
            out.append(f"{display} <{addr}>")
        elif addr:
            out.append(addr)
        elif display:
            out.append(display)
    return out


def _cc_display(cc):
    """Display names only, for the cc_display field."""
    return [(r.display_name or "").strip() for r in cc or [] if (r.display_name or "").strip()]


def _join_list(value):
    """fast_mail_parser returns headers as lists; join multi-value headers."""
    if isinstance(value, list):
        return "; ".join(v.strip() for v in value if v and v.strip())
    return (value or "").strip()


def _find_headers(headers, *name_substrings):
    """Case-insensitive header lookup by substring, returns joined values."""
    for key, values in headers.items():
        low = key.lower()
        if any(s in low for s in name_substrings):
            joined = _join_list(values)
            if joined:
                return joined
    return ""


def _parse_auth_results(auth_value):
    """Split an Authentication-Results header into (spf, dkim, dmarc) results.

    Example:
        spf=pass (sender IP is 1.2.3.4) smtp.mailfrom=x.com;
        dkim=pass (signature was verified) header.d=gmail.com;
        dmarc=pass action=none header.from=x.com
    """
    spf = dkim = dmarc = ""
    if not auth_value:
        return spf, dkim, dmarc

    # Methods in Authentication-Results are ';'-separated tag=value clauses.
    for clause in auth_value.split(";"):
        clause = clause.strip()
        if not clause:
            continue
        name, _, rest = clause.partition("=")
        name = name.strip().lower()
        value = rest.strip()
        if name == "spf" and not spf:
            spf = value
        elif name == "dkim" and not dkim:
            dkim = value
        elif name == "dmarc" and not dmarc:
            dmarc = value
    return spf, dkim, dmarc


def _dkim_domain(auth_value, dkim_value):
    """Domain from the DKIM clause (header.d=...), falling back to DKIM-Signature."""
    if auth_value:
        # header.d appears inside the dkim clause; take the first one.
        for clause in auth_value.split(";"):
            clause = clause.strip()
            if clause.lower().startswith("dkim"):
                match = re.search(r"header\.d=([^;\s]+)", clause, re.IGNORECASE)
                if match:
                    return match.group(1).strip()
    return ""


def _dkim_domain_from_signature(sig_value):
    """d= tag from a DKIM-Signature header value."""
    if not sig_value:
        return ""
    match = re.search(r"(?:^|;)\s*d=([^;\s]+)", sig_value, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _attachment_record(attachment):
    """Dict with filename, mimetype, and decoded bytes of one attachment.

    Attachment decoding is guarded: a part whose content cannot be decoded
    (e.g. corrupt base64) yields empty content and an error note in the
    record's "error" field instead of raising.
    """
    record = {
        "filename": attachment.filename or "",
        "mimetype": attachment.mimetype or "",
        "content_id": attachment.content_id or "",
        "content": b"",
        "error": "",
    }
    try:
        content = attachment.content
    except fast_mail_parser.ParseError as exc:
        record["error"] = f"decode failed: {exc}"
        return record

    if isinstance(content, bytes):
        record["content"] = content
    elif isinstance(content, str):
        record["content"] = content.encode("utf-8", "replace")
    return record


def _body(mail, errors):
    """Raw body: prefer the plain-text part, fall back to HTML.

    Body decoding is guarded so a broken part degrades to the other one
    (or an empty body) rather than raising; any failure is appended to
    *errors*.
    """
    plain = ""
    try:
        parts = mail.text_plain or []
        plain = "\n".join(p for p in parts if p)
    except fast_mail_parser.ParseError as exc:
        errors.append(f"text_plain: {exc}")
        plain = ""
    if plain:
        return plain
    try:
        parts = mail.text_html or []
        return "\n".join(p for p in parts if p)
    except fast_mail_parser.ParseError as exc:
        errors.append(f"text_html: {exc}")
        return ""


def _body_html(mail, errors):
    """Raw HTML body (empty when absent or undecodable).

    Used for URL / inline-image mining, which needs the HTML structure
    (img src, href attributes, cid: references) that the plain-text part
    of a multipart/alternative message does not carry.
    """
    try:
        parts = mail.text_html or []
        return "\n".join(p for p in parts if p)
    except fast_mail_parser.ParseError as exc:
        errors.append(f"text_html: {exc}")
        return ""


def _stdlib_addresses(value):
    """'Display Name <addr>' strings from a stdlib email address header."""
    out = []
    for display, addr in utils.getaddresses([value or ""]):
        display = (display or "").strip()
        addr = (addr or "").strip()
        if display and addr:
            out.append(f"{display} <{addr}>")
        elif addr:
            out.append(addr)
        elif display:
            out.append(display)
    return out


def _stdlib_body(msg, errors):
    """Body from a stdlib message: prefer plain text, fall back to HTML.

    Decode failures (unknown charset, corrupt transfer encoding, undecodable
    bytes) are appended to *errors* instead of propagating.
    """
    for kind in ("plain", "html"):
        try:
            part = msg.get_body(preferencelist=(kind,))
        except _STDLIB_DECODE_ERRORS as exc:
            errors.append(f"{kind} part: {exc}")
            part = None
        if part is not None:
            try:
                content = part.get_content()
            except _STDLIB_DECODE_ERRORS as exc:
                errors.append(f"{kind} decode: {exc}")
                content = None
            if content:
                return content if isinstance(content, str) else content.decode(
                    "utf-8", "replace"
                )
    return ""


def _stdlib_html(msg):
    """HTML body from a stdlib message (empty when absent/undecodable)."""
    try:
        part = msg.get_body(preferencelist=("html",))
        if part is None:
            return ""
        content = part.get_content()
        return content if isinstance(content, str) else content.decode("utf-8", "replace")
    except _STDLIB_DECODE_ERRORS:
        return ""


def _parse_eml_stdlib(raw):
    """Last-resort parse using the lenient stdlib email package.

    Used only when fast_mail_parser cannot parse the file at all (e.g. a
    corrupt base64 body part that even lazy mode rejects).
    """
    msg = email.message_from_bytes(raw, policy=policy.default)
    headers = {}
    for key, value in msg.items():
        headers.setdefault(key, []).append(value or "")

    auth_value = _find_headers(headers, "authentication-results")
    spf_result, dkim_result, dmarc_result = _parse_auth_results(auth_value)
    dkim_domain = _dkim_domain(auth_value, dkim_result)
    if not dkim_domain:
        dkim_domain = _dkim_domain_from_signature(
            _find_headers(headers, "dkim-signature")
        )
    received_spf = _find_headers(headers, "received-spf")
    if not spf_result and received_spf:
        spf_result = received_spf.split("(", 1)[0].strip().lower() or received_spf

    errors = []

    from_address, from_display = "", ""
    try:
        display, addr = utils.parseaddr(msg.get("From") or "")
        from_display, from_address = (display or "").strip(), (addr or "").strip()
    except _STDLIB_DECODE_ERRORS as exc:
        errors.append(f"from: {exc}")

    attachments = []
    try:
        iter_attachments = msg.iter_attachments()
    except _STDLIB_DECODE_ERRORS as exc:
        iter_attachments = None
        errors.append(f"attachments: {exc}")
    if iter_attachments is not None:
        for att in iter_attachments:
            record = {
                "filename": att.get_filename() or "",
                "mimetype": att.get_content_type() or "",
                "content_id": (att.get("Content-ID") or "").strip("<>"),
                "content": b"",
                "error": "",
            }
            try:
                payload = att.get_payload(decode=True)
                if isinstance(payload, (bytes, bytearray)) and payload:
                    record["content"] = bytes(payload)
            except _STDLIB_DECODE_ERRORS as exc:  # malformed attachment content
                record["error"] = f"decode failed: {exc}"
            attachments.append(record)

    body = _stdlib_body(msg, errors)

    return {
        "filename": "",
        "date": _parse_date(msg.get("Date")),
        "from_address": from_address,
        "from_display": from_display,
        "subject": (msg.get("Subject") or "").strip(),
        "to": _stdlib_addresses(msg.get("To")),
        "cc": _stdlib_addresses(msg.get("Cc")),
        "bcc": _stdlib_addresses(msg.get("Bcc")),
        "reply_to": _stdlib_addresses(msg.get("Reply-To")),
        "cc_display": [
            (d or "").strip()
            for d, _ in utils.getaddresses([msg.get("Cc") or ""])
            if (d or "").strip()
        ],
        "spf_result": spf_result,
        "dkim_result": dkim_result,
        "dkim_domain": dkim_domain,
        "dmarc_result": dmarc_result,
        "return_path": _join_list(headers.get("Return-Path")),
        "attachments": attachments,
        "body": body,
        "body_html": _stdlib_html(msg),
        "headers": _flat_headers(headers),
        "error": "; ".join(errors),
        "parse_mode": "stdlib",
    }


def _parse_fast_mail(raw):
    """Parse raw bytes with fast_mail_parser: "full" first, then "lazy".

    Returns (mail, mode, errors) with mode "full" or "lazy"; *errors* is a
    list of messages describing why "full" mode failed (empty when the
    pristine parse succeeded). Raises fast_mail_parser.ParseError if both
    modes fail.
    """
    try:
        return fast_mail_parser.parse_email(raw), "full", []
    except fast_mail_parser.ParseError as exc:
        errors = [f"full mode failed: {exc}"]
    mail = fast_mail_parser.parse_email(raw, mode="lazy")
    return mail, "lazy", errors


def _flat_headers(headers):
    """Lowercase-name -> joined-value dict of a record's raw headers.

    score.py needs the full header set (SCL/BCL/junk-routing headers,
    List-Unsubscribe, Received-SPF, ...) without re-parsing the .eml.
    """
    return {k.lower(): _join_list(v) for k, v in (headers or {}).items()}


def _record_from_fast_mail(mail, mode, filename, parse_errors):
    """Build the flat record dict from a fast_mail_parser mail object.

    *parse_errors* carries messages from earlier failed parse attempts
    (e.g. "full" mode decode failures) so the record's "error" field shows
    why a fallback was needed.
    """
    headers = mail.headers or {}

    auth_value = _find_headers(headers, "authentication-results")
    spf_result, dkim_result, dmarc_result = _parse_auth_results(auth_value)
    dkim_domain = _dkim_domain(auth_value, dkim_result)
    if not dkim_domain:
        dkim_domain = _dkim_domain_from_signature(
            _find_headers(headers, "dkim-signature")
        )

    received_spf = _find_headers(headers, "received-spf")
    if not spf_result and received_spf:
        # Received-SPF starts with the result word, e.g. "Pass (protection...)".
        spf_result = received_spf.split("(", 1)[0].strip().lower() or received_spf

    errors = list(parse_errors)
    attachments = []
    for a in mail.attachments:
        record = _attachment_record(a)
        if record["error"]:
            errors.append(f"attachment {record['filename'] or '(unnamed)'}: {record['error']}")
        attachments.append(record)
    body = _body(mail, errors)
    body_html = _body_html(mail, errors)

    from_ = mail.from_
    return {
        "filename": filename,
        "date": _parse_date(getattr(mail, "date", "") or ""),
        "from_address": (from_.address if from_ else "") or "",
        "from_display": (from_.display_name if from_ else "") or "",
        "subject": mail.subject or "",
        "to": _addresses(mail.to),
        "cc": _addresses(mail.cc),
        "bcc": _addresses(mail.bcc),
        "reply_to": _addresses(mail.reply_to),
        "cc_display": _cc_display(mail.cc),
        "spf_result": spf_result,
        "dkim_result": dkim_result,
        "dkim_domain": dkim_domain,
        "dmarc_result": dmarc_result,
        "return_path": _join_list(headers.get("Return-Path")),
        "attachments": attachments,
        "body": body,
        "body_html": body_html,
        "headers": _flat_headers(headers),
        "error": "; ".join(errors),
        "parse_mode": mode,
    }


def _parse_raw(raw, filename):
    """Parse raw message *bytes* into a flat record named *filename*.

    Shared by parse_eml (.eml files) and parse_mbox (individual messages
    split out of an mbox), so both sources produce identical records.
    """
    try:
        mail, mode, parse_errors = _parse_fast_mail(raw)
    except fast_mail_parser.ParseError:
        record = _parse_eml_stdlib(raw)
        record["filename"] = filename
        return record
    return _record_from_fast_mail(mail, mode, filename, parse_errors)


def parse_eml(path):
    """Parse one .eml file into a flat record dict.

    Parse errors are handled by the full/lazy/stdlib fallback; OSError is
    the only exception that propagates (unreadable file).
    """
    raw = Path(path).read_bytes()  # a file path silently parses nothing
    return _parse_raw(raw, Path(path).name)


def parse_mbox(path):
    """Yield one flat record per message in an mbox file, in file order.

    Gmail exports personal mail as a single mbox; splitting it here keeps
    the negative class on exactly the same parse path as the phishing
    corpus.  Records are named "<mbox-file>#<index>".  A message that
    cannot be read is reported on stderr and skipped rather than aborting
    the file, mirroring parse_eml_dir's behaviour.
    """
    path = Path(path)
    try:
        mbox = mailbox.mbox(str(path))
    except (mailbox.Error, ValueError, OSError) as exc:
        print(f"skipping {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return
    try:
        for index, message in enumerate(mbox):
            try:
                raw = message.as_bytes()
            except (mailbox.Error, OSError, ValueError) as exc:
                print(f"skipping {path.name}#{index}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            try:
                yield _parse_raw(raw, f"{path.name}#{index}")
            except (fast_mail_parser.ParseError, OSError, ValueError) as exc:
                print(f"skipping {path.name}#{index}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        mbox.close()


def parse_eml_dir(EMAIL_DIR):
    """Parse every .eml and .mbox under EMAIL_DIR (sorted), yielding records.

    Files that cannot be parsed at all are reported on stderr and skipped,
    so one malformed email never aborts a batch run.
    """
    paths = (sorted(Path(EMAIL_DIR).glob("*.eml"))
             + sorted(Path(EMAIL_DIR).glob("*.mbox")))
    for path in paths:
        try:
            if path.suffix.lower() == ".mbox":
                yield from parse_mbox(path)
            else:
                yield parse_eml(path)
        except (fast_mail_parser.ParseError, OSError, ValueError) as exc:
            print(f"skipping {path}: {type(exc).__name__}: {exc}", file=sys.stderr)


# ----------- EXECUTE -----------

if __name__ == "__main__":
    import json

    for record in parse_eml_dir(EMAIL_DIR):
        print(json.dumps(record, ensure_ascii=False, default=str))
