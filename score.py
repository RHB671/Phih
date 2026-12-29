"""Fusion layer: weighted heuristic risk scoring over enriched .eml records.

Consumes records already enriched upstream (eml.parse_eml -> extract.analyze_record,
which runs nlp.analyze_record, -> checks.check_record) and turns their signals
into one risk score, a verdict, and an auditable reasons list.

Signal extraction is pure -- no I/O, no models -- and every predicate degrades
to "no signal" when its underlying field is missing, so partially enriched
records still score.  Weights and thresholds live in WEIGHTS /
PHISHING_THRESHOLD / SUSPICIOUS_THRESHOLD and are intended to be calibrated
against labelled corpus data.

Also provides the entity-vs-domain comparison used by the brand signals:
``entity_domain_match`` classifies a brand entity against a domain as "exact"
(same registrable name), "substring" (brand embedded in the domain -- the
lookalike registration pattern) or "fuzzy" (near-miss / typosquat), after
normalizing case, diacritics, punctuation and common leet substitutions.
"""

import json
import os
import re
import unicodedata
from difflib import SequenceMatcher
from urllib.parse import urlparse

import tldextract

import gibberish

_TLDEXTRACT = tldextract.TLDExtract(suffix_list_urls=())


def _weights():
    """The WEIGHTS dict, overridden from PHIH_WEIGHTS_FILE when set.

    ``train_weights.py`` writes a learned {signal: weight} mapping there; the
    file lets a calibrated model replace the hand-tuned weights without any
    code change.  Entries missing from the file keep their default weight.
    """
    path = os.environ.get("PHIH_WEIGHTS_FILE")
    if not path or not os.path.isfile(path):
        return WEIGHTS
    try:
        with open(path, encoding="utf-8") as fh:
            learned = json.load(fh)
    except (OSError, ValueError) as exc:  # bad file: fall back to defaults
        print(f"warning: ignoring {path}: {exc}", flush=True)
        return WEIGHTS
    if not isinstance(learned, dict):
        print(f"warning: ignoring {path}: not a JSON object", flush=True)
        return WEIGHTS
    merged = dict(WEIGHTS)
    for name, value in learned.items():
        try:
            merged[str(name)] = float(value)
        except (TypeError, ValueError):
            continue
    return merged

# --------------------------------------------------------------------------
# Entity <-> domain comparison
# --------------------------------------------------------------------------

# Common leet substitutions folded before comparison ("g00gle" -> "google").
_LEET_FOLD = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s"})


def _norm(value):
    """Lowercase, fold diacritics and leet digits, drop non-alphanumerics."""
    value = unicodedata.normalize("NFKD", value or "")
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.translate(_LEET_FOLD)
    return re.sub(r"[^a-z0-9]", "", value.lower())


def registrable_domain(value):
    """eTLD+1 for a host, address, or URL string; '' when unusable.

    The "user@host" split only applies to a bare address (or a mailto:).
    It must not apply to a URL: an address in a query string or path
    ('AccountChooser?Email=x@gmail.com&continue=y') would otherwise be
    read as the host, scoring a Google sign-in link as a garbled domain.
    """
    text = (value or "").strip()
    if not text:
        return ""
    if "@" in text and not re.match(r"^[a-z][a-z0-9+.-]*://", text, re.I) \
            and not text.lower().startswith("mailto:"):
        text = text.rsplit("@", 1)[1]
    text = text.strip("<> ").rstrip(".")
    try:
        host = urlparse(text).hostname or text
    except ValueError:  # bracketed template placeholder: fall back to the raw text
        host = text
    parts = _TLDEXTRACT(host)
    if parts.domain and parts.suffix:
        return f"{parts.domain}.{parts.suffix}"
    return host.lower()


# Labels that score gibberish under the bigram model but are known-real
# brands/words.  Calibrated against a corpus scan: a few real names are
# simply un-English spellings (airbnb 0.0053, getdrip 0.0128, klaviyo
# 0.0171, foxnews 0.0112, postfiji, daf-mag, numzaan, tv-news, dropbox,
# netflix, workday).  Machine-generated hostnames (Droplet defaults, ESP
# bounce shapes) are deliberately NOT whitelisted -- flagging them is the
# point.  Keep this list small and justified.
_GIBBERISH_WHITELIST = {
    "airbnb", "dropbox", "netflix", "workday", "klaviyo", "getdrip",
    "foxnews", "tv-news", "postfiji", "daf-mag", "numzaan", "www-data",
    # Real image/tracking infrastructure seen in the corpus
    "imgprom", "pstmrk",
    # Real company subdomains (team-* is a common German corporate pattern)
    "team-bmw",
    # Real regional/brand domains seen in the corpus
    "takbirbd",
    # RPM packaging infrastructure: freshrpms.net / rpmforge.net are real
    # Fedora/EPEL repositories whose announcement lists saturate the ham
    # corpus, TRIUMF is Canada's particle-physics lab -- pronounceable
    # abbreviations the bigram model misreads as garbage.
    "freshrpms", "rpmforge", "triumf",
    # Labels the bigram model misreads as garbage.  Its training text is
    # English prose, so two ordinary families score below the cutoff: real
    # web domains built from uncommon letter combos (cygwin, cnsnews,
    # pcworld, sbcglobal, mobiusvc, dankohn, cdtmail) and English surnames
    # used as mailbox local parts (cjclark, kennykb, mccullj, jkohles,
    # bmcnett, mcmasjc).  Both families are enumerated because no letter
    # statistic separates them from DGA: "lerfjhax" (0.0091) scores below
    # "cjclark" (0.0091) and "psylux" (0.0068) above "mcmasjc" (0.0030),
    # so the model cannot rank them and only an enumerated allow-list can.
    "cygwin", "cnsnews", "pcworld", "sbcglobal", "mobiusvc", "dankohn",
    "cdtmail", "cjclark", "kennykb", "mccullj", "jkohles", "bmcnett",
    "mcmasjc",
}

# Local-part shapes that look machine-generated but are real addresses:
# "yyyy*" is the classic Mailman/list-archive id prefix and "ilug_*"/"zzzz*"
# are list-name handles.  Pronounceable-by-shape, so no bigram check needed.
_LIST_LOCAL_PART_RE = re.compile(
    r"^(?:[a-z]{1,6}(?:_[a-z0-9]+){1,3}"
    r"|([a-z])\1{2,}[a-z0-9]{2,})$"
)

# ESP bounce/tracking local-part shapes: long hex-ish ids and SES-style
# "0100018...-uuid-000000" tokens.  Random-looking by design; only the
# from/reply local parts are checked, and these shapes are skipped so
# legitimate mailing infrastructure does not fire.
_ESP_LOCAL_PART_RE = re.compile(
    r"(?:^[0-9a-f]{8,}(?:-[0-9a-f]{4,}){2,}$|^[a-z0-9]{10,}\d{3,}$)"
)

# Personal-name local parts ("first.last", "firstlast123") are real
# people's addresses, not machine garbage: skip them even when the model
# scores the spelling low ("raunaq.s", "julie.d").
_PERSONAL_LOCAL_PART_RE = re.compile(
    r"^[a-z]+[.-][a-z]{1,12}(?:[.-]?\d{1,4})?$"
)

# Public consumer webmail domains.  Same-domain-different-local-part between
# the From and Return-Path headers ("MR. MUSA" <x@gmail.com> bouncing via
# y7k9@gmail.com) means the visible sender is not the account that sent the
# mail -- the signature of a compromised/free account being used to phish,
# or of a relay hiding the real origin.
_WEBMAIL_DOMAINS = {
    "gmail.com", "googlemail.com",
    "yahoo.com", "ymail.com", "rocketmail.com", "aim.com",
    "outlook.com", "hotmail.com", "live.com", "msn.com", "hotmail.co.uk",
    "aol.com", "icloud.com", "me.com", "mac.com",
    "proton.me", "protonmail.com", "pm.me",
    "gmx.com", "gmx.net", "mail.com",
    "yandex.com", "yandex.ru", "mail.ru",
    "zoho.com", "tutanota.com", "hushmail.com",
}

# Public hosting / cloud-app platforms.  Phishing lures park on free tiers
# (Firebase, GitHub Pages, Netlify, Vercel, ...) because they are free, fast,
# and hard to takedown; a brand invoking one of these for its "landing page"
# is the classic free-hosting lure.
#
# CDN and generic file-host domains are deliberately NOT listed.  A CDN bucket
# is shared infrastructure that legitimate senders reference for static assets
# constantly, and any attacker can put a path on it: cloudfront.net alone
# fired on 6 of 54 benign messages and 0 of 50 phishing ones.  The signal is
# meant to say "the lure lives on a disposable free-tier project", which a CDN
# URL cannot.
_PUBLIC_HOSTING_DOMAINS = {
# App platforms / PaaS free tiers
"firebaseapp.com", "web.app", "firebaseio.com",
"netlify.app", "vercel.app", "herokuapp.com", "pages.dev",
"glitch.me", "replit.app", "repl.co", "surge.sh",
"azurewebsites.net", "cloudapp.net", "render.com",
# Static-site builders
"weebly.com", "wixsite.com", "wordpress.com", "blogspot.com",
"tumblr.com", "github.io", "gitlab.io", "neocities.org",
"webnode.com", "jimdosite.com", "carrd.co",
# Personal cloud-drive hosts where a shared file link is a lure destination
# (a Drive link in a bank "statement" is a lure).  docs.google.com / Forms are
# excluded: Google Forms links are ordinary infrastructure (sample-7's legit
# Google form), and only drive.google.com file links count as lures.
"onedrive.live.com", "sharepoint.com",
"drive.google.com",
"dropbox.com", "wetransfer.com", "mediafire.com",
}

# Email service providers whose infrastructure legitimately signs for, relays
# for, or bounces mail on behalf of the visible sender.  A domain split caused
# by one of these is relay plumbing, not impersonation: measured on the 54
# benign fixtures, all 8 dkim_domain_mismatch false positives and 14 of the
# return-path false positives were Mailchimp (mcsv.net/mcdlv.net/list-manage.
# com/mailchimpapp.net), HubSpot (hubspotemail.net/rsgsv.net), Amazon SES
# (amazonses.com) or SendGrid.  Unlike a URL host allowlist (see
# insecure_http's namespace hosts, which are attacker-unregistrable), an ESP
# domain is trivially registrable -- so this list only ever *suppresses* a
# signal, and the suppressed signals stay weighted low.
_ESP_DOMAINS = {
    "mcsv.net", "mcdlv.net", "list-manage.com", "mailchimpapp.net",
    "mcusercontent.com", "rsgsv.net", "hubspotemail.net",
    "amazonses.com", "sendgrid.net", "mailgun.org",
    "mailgun.net", "mta-sp.net", "sparkpostmail.com",
    "exacttarget.com", "sfmc.net", "mandrillapp.com",
    "mailinfr.net", "benchemail.com", "icontact.com",
    "constantcontact.com", "campaign-archive.com",
}


def _is_esp_domain(domain):
    """True for an ESP domain or any subdomain of one (e.g. us11.mcsv.net)."""
    dom = (domain or "").strip().lower()
    if not dom:
        return False
    return any(dom == esp or dom.endswith("." + esp) for esp in _ESP_DOMAINS)

# Microsoft EOP junk thresholds.  SCL (Sweep Confidence Level) >= 7 and
# BCL >= 7 are Microsoft's own "this is spam" verdicts; dest:J / RF:JunkEmail
# in X-MS-Exchange-Organization-MessageDirectionality / X-MS-Exchange-AntiSpam-
# MessageInfo say the message was routed to the Junk Email folder.
_SCL_JUNK_THRESHOLD = 7
_BCL_JUNK_THRESHOLD = 7

# Adult/explicit-content keyword tokens for the sender-domain-vs-content
# mismatch check (calibrated to stay specific: "gratis", "aanbieden", "kopen"
# alone are ordinary marketing words and must not fire the signal).
_EXPLICIT_TOKENS = (
    "expliciete", "explicit", "adult", "seks", "sex", "porno", "porn",
    "xxx", "erotiek", "erotica", "18+", "18 jr", "18 jaar", "volwassene",
    "volgende site", "naakte", "naakt", "naar de site", "seksdate",
    "sexdate", "datingsite", "dating site", " webcam", "camchat",
)

# Cloud/VPS providers whose domains phishers rent disposable servers on.
# Distinct from public-hosting platforms: these are raw compute hosts
# (no site-builder branding), so they stay a soft signal, not an override.
_VPS_HOSTING_DOMAINS = {
    "digitalocean.com", "vultr.com", "linode.com",
    "hetzner.com", "hetzner.cloud", "ovh.com", "ovh.net",
    "contabo.com", "scaleway.com", "upcloud.com",
    "lightsail.amazonaws.com", "ec2.amazonaws.com",
    "compute.amazonaws.com", "elasticbeanstalk.com",
    "amazonaws.com",
    "vps.net", "hostinger.com", "hostgator.com", "bluehost.com",
    "dreamhost.com", "siteground.com", "namecheap.com",
}

# --------------------------------------------------------------------------
# Microsoft-filter + content/infrastructure helpers (sample-11 class)
# --------------------------------------------------------------------------


def _header_lookup(headers, *name_substrings):
    """Case-insensitive header lookup by exact name, returns the joined value.

    Exact (not substring) matching: 'List-Unsubscribe-Post' must not be
    returned for 'List-Unsubscribe'.  Header keys keep their original
    case in fast_mail_parser records, so lowercase both sides.
    """
    want = {s.lower() for s in name_substrings}
    for key, value in headers.items():
        if key.lower() in want:
            if isinstance(value, list):
                value = "; ".join(str(v) for v in value if v)
            return str(value or "")
    return ""


# Mailing-list infrastructure headers: RFC 2369 List-* plus the Mailman /
# ezmlm / mlmmj extensions.  List-distributed mail has From naming the poster
# while Return-Path/Reply-To/List-Unsubscribe point at the list server, and
# Received chains carry hop clock skew -- none of that is a sender-identity
# signal, so the identity signals below suppress for lists.  The test needs
# real infrastructure, though: phishing fakes single List-*/Sender headers to
# slip past list filters, so one lone List-* header (or a bare Sender:) does
# not qualify -- require the strong Mailman/ezmlm markers, Precedence, or at
# least two RFC 2369 List-* headers together.
_LIST_HEADER_NAMES = {
    "list-id", "list-subscribe", "list-unsubscribe", "list-help",
    "list-post", "list-archive", "list-owner",
}
_LIST_STRONG_NAMES = {
    "x-mailing-list", "x-mailing-list-url", "x-beenthere", "x-loop",
    "x-ml-info", "x-ml-survival", "x-ml-archives", "x-post-of",
}


def _is_mailing_list(record):
    """True when the record shows mailing-list distribution infrastructure."""
    headers = record.get("headers") or {}
    list_count = 0
    for key in headers:
        low = str(key).lower()
        if low in _LIST_HEADER_NAMES:
            list_count += 1
        elif low in _LIST_STRONG_NAMES or low.startswith(("x-mailman", "x-ml-")):
            return True
    precedence = _header_lookup(headers, "precedence").strip().lower()
    if precedence.split(" ", 1)[0] in ("list", "bulk", "junk"):
        return True
    return list_count >= 2


def _ms_junk_headers(record):
    """(scl, bcl, junk_routed) from Microsoft's own verdict headers.

    SCL >= 7 or BCL >= 7 or an explicit junk-folder routing marker
    (dest:J / RF:JunkEmail) means Microsoft already judged the message
    spam/junk.  BCL is not a standalone header: it is embedded in the
    X-Microsoft-Antispam value ("BCL:9;").  The routing markers live in
    X-Microsoft-Antispam-Mailbox-Delivery (sample-11, sample-148) and in
    X-MS-Exchange-Organization-MessageDirectionality; both are scanned.
    Missing/unparseable values degrade to (0, 0, False).
    """
    headers = record.get("headers") or {}

    scl = 0
    match = re.search(r"(\d+)",
                      _header_lookup(headers, "x-ms-exchange-organization-scl"))
    if match:
        scl = int(match.group(1))
    bcl = 0
    match = re.search(r"BCL:\s*(\d+)",
                      _header_lookup(headers, "x-microsoft-antispam"),
                      re.IGNORECASE)
    if match:
        bcl = int(match.group(1))
    junk_routed = False
    for key, value in headers.items():
        low_key = key.lower()
        if not (low_key.startswith("x-microsoft-antispam")
                or low_key == "x-ms-exchange-organization-messagedirectionality"):
            continue
        low = str(value or "").lower()
        if "dest:j" in low or "rf:junkemail" in low:
            junk_routed = True
            break
    return scl, bcl, junk_routed


def _explicit_content_hits(text):
    """Count of explicit/adult keyword tokens present in *text* (case-folded)."""
    low = (text or "").lower()
    return sum(1 for tok in _EXPLICIT_TOKENS if tok in low)


def _unsubscribe_domains(record):
    """Registrable domains of every List-Unsubscribe destination (http + mailto)."""
    headers = record.get("headers") or {}
    value = _header_lookup(headers, "list-unsubscribe")
    if not value:
        return []
    domains = []
    for match in re.finditer(r"<(https?://[^\s>]+)>", value, re.IGNORECASE):
        dom = registrable_domain(match.group(1))
        if dom:
            domains.append(dom)
    for match in re.finditer(r"<mailto:([^\s>]+)", value, re.IGNORECASE):
        addr = match.group(1)
        if "@" in addr:
            dom = registrable_domain(addr.rsplit("@", 1)[1])
            if dom:
                domains.append(dom)
    return sorted(set(domains))


def _parse_http_date(text):
    """ISO-8601 (from eml._parse_date) or RFC 2822 Date -> aware datetime.

    Records carry the already-normalized ISO string; raw headers (the
    Received chain) carry RFC 2822.  Naive values are assumed UTC.
    """
    from datetime import datetime, timezone
    text = (text or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        from email.utils import parsedate_to_datetime
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _date_in_future(record):
    """True when the Date header is later than the first Received hop.

    Scammers set a future Date so the message looks recent/urgent; Spam-
    Assassin calls this DATE_IN_FUTURE.  Compares the record's parsed
    'date' against the earliest timestamp in the Received chain; missing
    or unparseable values degrade to False.
    """
    date_dt = _parse_http_date(record.get("date") or "")
    if date_dt is None:
        return False
    # Earliest Received timestamp: the first hop the message passed.
    headers = record.get("headers") or {}
    earliest = None
    for key, value in headers.items():
        if not key.lower().startswith("received"):
            continue
        for match in re.finditer(r";\s*([^;]+)", str(value or "")):
            hop = _parse_http_date(match.group(1))
            if hop is not None and (earliest is None or hop < earliest):
                earliest = hop
    if earliest is None:
        return False
    gap_s = (date_dt - earliest).total_seconds()
    # Two-sided window.  Lower bound (5 min): real mail has Date and the
    # first Received hop minutes apart; anything beyond is anomalous
    # (corpus scan: 95% of emails sit at ~0 gap).  Upper bound (24h):
    # beyond that is deliberate clock inflation; Gmail/Outlook/Yahoo flag
    # Date offsets over 24h, and sample-195's ~6.8h sextortion lure sits
    # inside this bound (bulk-legit mailings can sit at ~16h).
    return 300 < gap_s <= 24 * 3600


# Era cutoffs: signals that only mean something for mail from a given year.
# SPF/DKIM first appeared in 2004/2006, so pre-2006 mail legitimately carries
# no authentication results at all; HTTPS and live links became the norm
# around 2010, so older http:// URLs and dead hosts are period-typical.
_ERA_CUTOFFS = {"missing_auth": 2006, "insecure_http": 2010,
                # A certificate check is a statement about the host's state
                # *now*, so it says nothing about mail from years ago: 2002
                # list mail links to lists.sourceforge.net / RSS-feed pixels
                # whose certs have since expired or been replaced, and the
                # check then flags benign mail.  Treat pre-2010 certificates
                # as historical evidence only (corroborating weight), never
                # as a hard verdict.
                "invalid_cert": 2010}


def _record_year(record):
    """Year of the Date header, or None when missing/unparseable."""
    dt = _parse_http_date(record.get("date") or "")
    return dt.year if dt else None


def _era_allows(record, signal):
    """False when the record predates the era *signal* is meaningful for.

    An unparseable Date degrades to allowed -- a missing header never
    silences a signal.
    """
    cutoff = _ERA_CUTOFFS.get(signal)
    if cutoff is None:
        return True
    year = _record_year(record)
    return year is None or year >= cutoff


def _garbled_segment(segment):
    """Gibberish check for one local-part segment.

    Beyond the bigram model, a long consonant cluster (>=6 consonants
    with no vowel between them) is unpronounceable in any language --
    the signature of random-letter tokens ("BRZPLSKY", the letter runs
    inside "UN40E3N9E0R7P9BW8RT3783G").  Brand+number local parts
    ("correios925221") are pronounceable and not flagged.
    """
    letters = re.sub(r"[^a-z]", "", (segment or "").lower())
    if re.search(r"[bcdfghjklmnpqrstvwxz]{6}", letters):
        return True
    if _LIST_LOCAL_PART_RE.match(letters):
        return False
    return gibberish.gibberish(segment)


def _garbled_domain(host):
    """Registrable domain of a host/address whose labels look garbled.

    A label is garbled when it is a long all-digit run (numeric DGA) or
    scores below the gibberish cutoff under the bigram character model.
    """
    dom = registrable_domain(host)
    if not dom:
        return ""
    for label in dom.split("."):
        if label in _GIBBERISH_WHITELIST:
            continue
        if label.isdigit() and len(label) >= 10:
            return dom
        if _LIST_LOCAL_PART_RE.match(label):
            continue
        if _garbled_segment(label):
            return dom
    return ""


def _local_part(value):
    """Bare local part from an address or 'Display <addr>' string.

    The address is the text inside the LAST '<...>' group: a display name may
    itself contain '>' or '<' ('Robin Lynn Frank <rlfrank-dated-...@x>') and
    some headers nest quotes, so slicing off the first '<' kept display-name
    fragments in the local part and made real addresses look garbled.
    """
    text = (value or "").strip()
    if "<" in text:
        open_at = text.rfind("<")
        close_at = text.rfind(">")
        if close_at > open_at:
            text = text[open_at + 1:close_at]
    if "@" not in text:
        return ""
    return text.rsplit("@", 1)[0].strip()


def _first_address(value):
    """First address string of a field that may be a list or 'Display <addr>'."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return value or ""


def _host_is_in(host, domains):
    """True when a host or URL is in a known domain set.

    Accepts a bare host or a full URL (the hostname is extracted); also
    matches subdomains of a listed host ("x.firebaseapp.com" under
    "firebaseapp.com") by walking the host labels from the full host down.
    """
    text = (host or "").strip().lower()
    if not text:
        return False
    try:
        hostname = urlparse(text).hostname or text
    except ValueError:  # bracketed template placeholder: fall back to the raw text
        hostname = text
    if hostname in domains:
        return True
    labels = hostname.split(".")
    for i in range(len(labels)):
        if ".".join(labels[i:]) in domains:
            return True
    dom = registrable_domain(text)
    return bool(dom) and dom in domains


def _garbled_local_part(value):
    """(local, True) when a local part looks machine-garbled; ('', False).

    Mirrors the from/reply-to garble check: bigram gibberish model plus the
    consonant-cluster rule, skipping the ESP bounce-id shape and
    personal-name patterns (real people's addresses).  Also skips
    '.onmicrosoft.com' tenant domains, whose subdomains are machine-
    generated by design.  Known ESP/bounce domains are NOT skipped: a
    garbled return-path local part is a weak phishing tell even on mailing
    infrastructure, and the signal is weighted low so it never flips a
    verdict alone.
    """
    addr = _first_address(value)
    if "@" not in addr:
        return "", False
    # Parse with _local_part so a "Display <addr>" return-path yields the
    # address, not a display-name fragment.
    local = _local_part(addr)
    domain = addr.rsplit("@", 1)[-1].strip()
    low = local.lower()
    if (not local or local in _GIBBERISH_WHITELIST or "+" in low
            or _ESP_LOCAL_PART_RE.match(low)
            or _PERSONAL_LOCAL_PART_RE.match(low)
            or _LIST_LOCAL_PART_RE.match(low)
            or domain.lower().endswith(".onmicrosoft.com")):
        return "", False
    if any(_garbled_segment(seg) for seg in low.split("-")):
        return local, True
    return "", False


# Signals that, alongside the classifier, make its verdict worth acting on.
# Deliberately excludes weak/era-dependent tells (invalid_cert on old mail,
# missing_auth) so a classifier call on ordinary prose cannot manufacture a
# verdict by itself.
_MODEL_CORROBORATORS = {
    "phishing_intent", "brand_lure_combo", "blocked_url",
    "malicious_reputation", "dmarc_fail", "dkim_domain_mismatch",
    "microsoft_junk_routed", "hidden_text",
    "same_color_text", "image_only_email",
    "image_map_hotspot", "header_obfuscation", "unicode_homoglyphs",
    "entity_obfuscation", "bare_lure_url",
    "hidden_payload_blob", "invisible_chars",
    "dga_domain", "brand_lookalike_domain", "url_shortener",
    "public_hosting_sender", "webmail_localpart_mismatch",
}

# Authentication results the classifier may lean on when it is the strongest
# available tell.  A failed DMARC/SPF/DKIM check is a per-message fact about
# this mail, unlike an expired certificate on a 2002 link, so a confident
# classifier call plus a broken auth chain is enough to act on (sample-4:
# SPF fail + classifier 0.999 on a subscription-cancel lure).
_MODEL_AUTH_CORROBORATORS = {"dmarc_fail", "spf_fail", "dkim_fail",
                             "dkim_domain_mismatch", "returnpath_mismatch"}


def _corroborates(signals):
    """True when at least one non-classifier signal supports the classifier."""
    return (any(name in _MODEL_CORROBORATORS for name in signals)
            or any(name in _MODEL_AUTH_CORROBORATORS for name in signals))


def _brand_in_identity(record):
    """True when a brand/company entity appears as a word in the From display
    name.

    Only the display name counts.  The subject is discussion *content*: on a
    mailing list the subject routinely names vendors the senders are talking
    about ("[ILUG] Sun Solaris..", "Re: Apple Sauced...again"), and treating
    that as an identity claim made the signal fire on prose.  538 of 584
    brand-signal rows in the benign easy_ham corpus were subject-only.
    Body-only mentions are content for the same reason.
    """
    entities = (((record.get("nlp") or {}).get("entities") or {}).get("entities")) or []
    context = record.get("from_display") or ""
    if not context.strip():
        return False
    for e in entities:
        text = (e.get("text") or "").strip()
        if e.get("label") in _BRAND_LABELS and text and re.search(
                r"(?<![a-z])" + re.escape(text) + r"(?![a-z])",
                context, re.IGNORECASE):
            return True
    return False


_TIER_RANK = {"exact": 0, "substring": 1, "fuzzy": 2}


def entity_domain_match(entity, domain):
    """'exact' | 'substring' | 'fuzzy' | None for one entity/domain pair.

    exact     - normalized entity equals the registrable name or a domain label
    substring - brand embedded in the domain (lookalike registration pattern)
    fuzzy     - near-miss / typosquat similarity to the registrable name
    """
    e, d = _norm(entity), _norm(domain)
    if not e or not d:
        return None
    parts = _TLDEXTRACT(domain)
    reg = _norm(parts.domain) or d
    labels = [p for p in d.split(".") if p]
    if e == reg or e in labels:
        return "exact"
    if len(e) >= 4 and (e in d or any(e in label for label in labels)):
        return "substring"
    if SequenceMatcher(None, e, reg).ratio() >= 0.8:
        return "fuzzy"
    return None


def _record_domains(record):
    """Sender + URL registrable domains present on a record."""
    domains = set()
    sender = registrable_domain(record.get("from_address") or "")
    if sender:
        domains.add(sender)
    for entry in record.get("url_checks") or []:
        etld1 = entry.get("etld1") or ""
        if etld1:
            domains.add(etld1)
    for url in record.get("urls") or []:
        dom = registrable_domain(url)
        if dom:
            domains.add(dom)
    return domains


_BRAND_LABELS = ("brand", "company")


def brand_domain_signals(record):
    """(lookalike, unmatched) brand-impersonation booleans for one record.

    lookalike - some brand/company entity substring/fuzzy-matches a domain
                the sender does NOT own (typosquat or lookalike registration)
    unmatched - brand entities exist, none exactly matches any domain, and at
                least one entity matches nothing at all (brand invoked, no
                domain anywhere near it)

    A brand that matches the SENDER's own registrable domain is the sender's
    real identity, not an impersonation target: "Panasas Inc" on panasas.com,
    "MSN Hotmail" on hotmail.com, "infinetivity" on infinetivity.com.  Only
    substring/fuzzy near-misses on a *different* domain are lookalikes, so
    the sender's own domain is scored for exact identity only.
    """
    entities = (((record.get("nlp") or {}).get("entities") or {}).get("entities")) or []
    brands = [
        e.get("text", "") for e in entities
        if e.get("label") in _BRAND_LABELS and (e.get("text") or "").strip()
    ]
    domains = _record_domains(record)
    if not brands or not domains:
        return False, False
    sender_dom = registrable_domain(record.get("from_address") or "")
    tiers = {}
    for brand in brands:
        best = None
        for domain in domains:
            tier = entity_domain_match(brand, domain)
            if tier and domain == sender_dom and tier != "exact":
                continue  # sender's own identity, not a lookalike target
            if tier and (best is None or _TIER_RANK[tier] < _TIER_RANK[best]):
                best = tier
        tiers[brand] = best
    lookalike = any(t in ("substring", "fuzzy") for t in tiers.values())
    exact = any(t == "exact" for t in tiers.values())
    unmatched = not exact and any(t is None for t in tiers.values())
    return lookalike, unmatched


# --------------------------------------------------------------------------
# Weighted scoring
# --------------------------------------------------------------------------

WEIGHTS = {
    "blocked_url": 3.0,
    "malicious_reputation": 2.0,
    "dmarc_fail": 2.0,
    "spf_fail": 1.0,
    "dkim_fail": 1.0,
    # DKIM signing domain (header.d=) differing from the sender domain.
    # Legitimate bulk mail signs through an ESP and trips this constantly:
    # all 8 benign false positives are Mailchimp (gmail.mcsv.net) signing for
    # therookies.co and HubSpot (bf57x.hubspotemail.net) signing for
    # rokoko.com.  20.4% of benign vs 34.4% of phishing (lift 1.69) -- the
    # weakest floor signal by margin.  Weight lowered to match the actual auth
    # failures (spf_fail/dkim_fail) and demoted out of SUSPICIOUS_FLOOR_SIGNALS.
    "dkim_domain_mismatch": 1.0,
    "returnpath_mismatch": 1.0,
    "from_reply_mismatch": 1.0,
    "brand_no_domain_match": 2.0,
    "brand_lookalike_domain": 2.0,
    "mime_mismatch_suspicious": 2.0,
    # Hidden-color and display:none prose is a legitimate bulk-mail idiom
    # (preview snippets, footer links) as much as an evasion tell: 13% of
    # benign vs 28% of phishing, 26% vs 62%.  Correlated, so kept as weak
    # corroboration rather than dropped -- but at a third of a hard tell.
    "hidden_text": 0.5,
    "same_color_text": 0.5,
    "invisible_chars": 1.5,
    # A hidden block holding one long high-entropy blob is an encoded
    # payload, not prose: 62% of phishing vs 0% of benign in the corpus, so
    # this family's cleanest discriminator gets a weight above the rest.
    "hidden_payload_blob": 3.0,
    "entity_obfuscation": 1.5,
    "phishing_intent": 2.0,
    "ip_url": 1.5,
    "invalid_cert": 1.5,
    "qr_code": 1.0,

    "insecure_http": 0.5,
    "header_obfuscation": 2.0,
    "unicode_homoglyphs": 2.0,
    "missing_auth": 1.5,
    "image_only_email": 1.5,
    "image_map_hotspot": 1.5,
    "url_shortener": 1.5,
    "dga_domain": 1.5,
    "brand_lure_combo": 2.0,
    # Phishing-classifier verdict (cybersectony DistilBERT).  Weight 0.0: the
    # signal is recorded as an observation for the data-science study but never
    # contributes to the score.  It saturated at ~1.0 on ordinary mailing-list
    # prose and fired on 22 of 25 flagged benign fixtures, because the
    # _corroborates() gate was satisfied by the very ESP-infrastructure
    # signals that produce the false positive in the first place.  It also
    # duplicates the lexicon's phishing_intent, which is the signal the study
    # actually reports.  Kept in WEIGHTS so PHIH_WEIGHTS_FILE can re-enable it.
    "model_phishing": 0.0,
    # Free-tier public-hosting platforms (firebaseapp, github.io, ...).
    "public_hosting_url": 1.5,
    # Same webmail domain, different local part between From and Return-Path.
    "webmail_localpart_mismatch": 1.5,
    # Brand invoked while sender/return-path sit on a free webmail domain.
    "brand_webmail": 2.0,
    # Cloud/VPS provider domain (disposable-server signature).
    "vps_hosting_url": 1.0,
    # Machine-garbled Return-Path local part (bounce/relay id shape on a
    # non-ESP domain).  Low weight: ~10% of the corpus has one, and many
    # are legitimate mailing infrastructure; only meaningful in combination.
    "garbled_returnpath": 1.0,
    # Microsoft's own filters already routed the message to Junk Email
    # (SCL/BCL >= 7 or dest:J / RF:JunkEmail).  Weight 2.0 as corroboration,
    # but deliberately NOT a hard verdict and NOT an attacker-behavior signal:
    # it is the collection environment's judgement, not the attacker's choice.
    # It fires on 84% of the corpus and rises monotonically with the collection
    # years (2022 77% -> 2026 92%), i.e. it tracks when the honeypot captured
    # the mail, and 4,397 of 9,418 firings rest on junk-folder routing alone
    # with no SCL/BCL >= 7.  Zero false fires on the 54 benign messages, so it
    # is safe to keep as corroboration; demoted out of HARD_PHISHING_SIGNALS
    # because a junk-folder prior is not proof (see ds/HANDOFF.md sec. 6).
    "microsoft_junk_routed": 2.0,
    # Body content unrelated to the sender's claimed domain (a hardware
    # shop sending explicit-content ads): affiliate spam signature.
    "sender_domain_content_mismatch": 1.5,
    # List-Unsubscribe destinations on domains unrelated to the From
    # domain: bulk affiliate-spam ops, not a real merchant.
    "unsubscribe_domain_mismatch": 1.5,
    # No reverse DNS (PTR) on the sending mail server: legitimate mail
    # servers have one; the collector's own "+100 Spam score" note is the
    # corroborating evidence.
    "no_reverse_dns": 1.0,
    # DKIM unsigned (dkim=none): weak on its own, corroborating only.
    "dkim_unsigned": 0.5,
    # Body is only a URL (plus whitespace): the link IS the message --
    # classic lure delivery (sample-127's Drive preview link).
    "bare_lure_url": 1.5,
    # A crypto address (BTC/ETH/LTC) in the body: sextortion/ransom scams
    # demand payment to an on-chain address (sample-195).

    # Public-hosting platform as the SENDER domain (not just a URL
    # destination): a free-tier Firebase project sending "noreply" mail is
    # disposable phishing infrastructure (sample-148).
    "public_hosting_sender": 1.5,
    # Date header later than the first Received hop: the sender's clock is
    # wrong on purpose (DATE_IN_FUTURE in SpamAssassin terms).
    "date_in_future": 0.5,
    # A password-encrypted attachment.  Encryption hides the lure's text,
    # images and link annotations from every extractor, so it defeats the
    # whole downstream pipeline by design (sample-669: RC4 PDF with the
    # password printed in the body -> risk_score 0, verdict benign).
    # The encryption itself is the attacker's choice and is flagged without
    # needing to decrypt anything; 40 of 12,271 corpus emails carry one.
    "encrypted_attachment": 2.0,
    # A PDF whose own text carries a coercive lure and whose link annotations
    # point at an already-flagged domain: the document is the delivery
    # mechanism, not a wrapper.  Conjunction of two attacker-chosen facts on
    # one attachment, so it outweighs either leg alone.
    "pdf_malicious_content": 3.0,
}

PHISHING_THRESHOLD = 6.0
SUSPICIOUS_THRESHOLD = 3.0

# Signals that alone force a phishing verdict regardless of score.  The
# pipeline keeps running and records every other signal; only the verdict
# mapping changes.
# Note ip_url is deliberately absent: a bare-IP host is strong evidence but
# also appears in legitimate mail (mailing-list archive links, internal
# hosts), so it contributes weight rather than auto-verdicting.
# Note microsoft_junk_routed is deliberately absent too: it records Microsoft
# EOP's verdict on mail this corpus was captured from, which is a property of
# the collection pipeline, not of the attacker.  It fires on 84% of messages
# and would auto-verdict most of the corpus.
HARD_PHISHING_SIGNALS = {"dmarc_fail"}

# Signals that alone guarantee at least "suspicious"; scores/thresholds can
# still raise them to phishing.
# Note dkim_domain_mismatch is deliberately absent: an ESP signing domain is
# not a sender-domain mismatch in any meaningful sense (see WEIGHTS), so it
# contributes weight but cannot force a verdict on its own.
SUSPICIOUS_FLOOR_SIGNALS = {
    "brand_no_domain_match",
    "malicious_reputation",
    "dga_domain",
    "returnpath_mismatch",
    "from_reply_mismatch",
    "webmail_localpart_mismatch",
    "brand_webmail",
    "sender_domain_content_mismatch",
    "unsubscribe_domain_mismatch",
    "no_reverse_dns",
    "bare_lure_url",
    "encrypted_attachment",
}

# domainhunter returns free-form categorization strings; these tokens mark a
# verdict we can trust as malicious.
_MALICIOUS_TOKENS = ("malicious", "phishing", "spam", "abuse", "high risk")

# Publicly known URL-shortener services whose eTLD+1 hides a lure's real
# destination.  Only public services are listed: private/self-hosted
# shortener instances (corporate link wrappers, personal shor.as-style
# deployments) are indistinguishable from ordinary domains and are not
# flagged.
_SHORTENER_HOSTS = {
    # General-purpose public shorteners
    "bit.ly", "bit.do", "tinyurl.com", "tiny.cc", "t.co", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "rb.gy", "t.ly", "ht.ly",
    "j.mp", "cli.gs", "tic.io", "v.gd", "py.gg", "di.ms", "snip.ly",
    "geni.us", "supr.li", "cort.as", "shorturl.at", "shorturl.com",
    "shorte.st", "adf.ly", "trib.al", "on.cr", "gurl.to", "ny.ms",
    # Brand-operated public shorteners
    "lnkd.in",   # LinkedIn
    "fb.me",     # Facebook
    "mzl.la",    # Spotify
    "amzn.to",   # Amazon
    # Additional shorteners seen in the corpus
    "cutt.us",   # sample-148 crypto-lure shortener
    "page.link", # Google Firebase Dynamic Links (sample-148)
}


def _pdf_lure_hits(record, bad_domains):
    """[(filename, [flagged domains])] for PDFs carrying a lure and a bad link.

    Both legs must hold on the *same* attachment: its own text hits the
    coercive lure lexicon, and one of the link annotations it carries resolves
    to a domain already judged malicious by reputation.  Kept links only --
    those are the ones checks.check_record actually looked up, so an
    un-checked padding link can never manufacture a hit.
    """
    from nlp import has_lure_intent

    etld1_of = {
        entry.get("url"): entry.get("etld1") or ""
        for entry in record.get("url_checks") or [] if entry.get("url")
    }
    hits = []
    for info in record.get("attachments_analysis") or []:
        kept = info.get("doc_links_kept") or []
        if not kept or not has_lure_intent(info):
            continue
        flagged = sorted(
            {etld1_of.get(url) or registrable_domain(url) for url in kept}
            & set(bad_domains)
        )
        if flagged:
            hits.append((
                info.get("filename") or f"attachment[{info['index']}]", flagged
            ))
    return hits


def score_record(record):
    """Add record["risk"] = {score, verdict, signals, reasons} and return it."""
    signals = {}
    is_list = _is_mailing_list(record)

    url_checks = record.get("url_checks") or []
    blocked = sum(1 for u in url_checks if (u.get("ubo") or {}).get("blocked"))
    if blocked:
        signals["blocked_url"] = f"{blocked} URL(s) on blocklists"

    reputation = record.get("domain_reputation") or {}
    bad_domains = sorted(
        d for d, services in reputation.items()
        if isinstance(services, dict)
        and any(tok in str(v).lower() for v in services.values()
                for tok in _MALICIOUS_TOKENS)
    )
    if bad_domains:
        signals["malicious_reputation"] = "malicious verdict: " + ", ".join(bad_domains)

    # DMARC: treat permerror/temperror as a failure.  A permanent/temporary
    # error means the policy could not be evaluated (broken DMARC DNS
    # record) -- as untrustworthy as a fail for trust purposes.  "none"
    # (no DMARC record) is not an error: unsigned mail is handled by
    # missing_auth / dkim_unsigned instead.
    dmarc_low = (record.get("dmarc_result") or "").lower()
    if "fail" in dmarc_low:
        signals["dmarc_fail"] = "DMARC fail"
    elif "permerror" in dmarc_low or "temperror" in dmarc_low:
        signals["dmarc_fail"] = "DMARC " + (
            "permerror" if "permerror" in dmarc_low else "temperror"
        )
    if "fail" in (record.get("spf_result") or "").lower():
        signals["spf_fail"] = "SPF fail"
    if "fail" in (record.get("dkim_result") or "").lower():
        signals["dkim_fail"] = "DKIM fail"

    sender_dom = registrable_domain(record.get("from_address") or "")
    path_dom = registrable_domain(record.get("return_path") or "")
    # Mailing lists rewrite Return-Path to the list's bounce address, and ESPs
    # (Mailchimp, HubSpot, SES) do the same on a sender's behalf, so a
    # From/Return-Path domain split across either is relay infrastructure,
    # not impersonation.
    if (sender_dom and path_dom and sender_dom != path_dom
            and not is_list and not _is_esp_domain(path_dom)):
        signals["returnpath_mismatch"] = f"{sender_dom} vs {path_dom}"

    # From vs Reply-To domain mismatch: the visible sender and the address
    # replies go to are different organizations (brand impersonation routes
    # the victim's answer to the attacker).  Legit mail does this too
    # (lists, shared inboxes, ESP reply handlers like Mailchimp's
    # inbound.mailchimpapp.net), hence suspicious-floor weight, not hard.
    reply_dom = registrable_domain(_first_address(record.get("reply_to")))
    # Lists set Reply-To to the list address so replies reach the group.
    if (sender_dom and reply_dom and sender_dom != reply_dom
            and not is_list and not _is_esp_domain(reply_dom)):
        signals["from_reply_mismatch"] = f"{sender_dom} vs {reply_dom}"

    # DKIM signing domain (header.d=) should align with the sender domain;
    # a mismatch means the message was signed by someone else (relay abuse
    # or spoofed alignment).  "none" (unsigned) is not a domain: skip.
    dkim_dom = (record.get("dkim_domain") or "").strip().lower()
    if dkim_dom and dkim_dom != "none" and sender_dom:
        dk_reg = registrable_domain(dkim_dom)
        # An ESP signing for the sender is the normal case for bulk mail and
        # is not evidence of anything (see _ESP_DOMAINS).
        if dk_reg and dk_reg != sender_dom and not _is_esp_domain(dk_reg):
            signals["dkim_domain_mismatch"] = (
                f"header.d={dkim_dom} vs sender {sender_dom}"
            )

    lookalike, unmatched = brand_domain_signals(record)
    if lookalike:
        signals["brand_lookalike_domain"] = "brand lookalike/typosquat domain"
    # A brand mentioned only in body prose is content, not an identity claim
    # ("...the UPS driver...", "apple pie"): require the brand in the headers
    # (display name/subject) or a lookalike domain before calling it invoked.
    identity = _brand_in_identity(record)
    if unmatched and (identity or lookalike):
        signals["brand_no_domain_match"] = "brand invoked, no matching domain"
    nlp = record.get("nlp") or {}
    if unmatched and (identity or lookalike) \
            and ((nlp.get("sentiment") or {}).get("phishing_intent")):
        signals["brand_lure_combo"] = "brand invoked, no domain match, plus lure intent"

    # --- Encrypted attachment ---------------------------------------------
    # An encrypted lure is unreadable by text/image/URL extraction, which is
    # exactly why attackers use it.  When the password is printed in the same
    # message we recover it and extract normally; when it is not, the
    # document stays opaque and that opacity is itself the finding.
    encrypted = [
        a for a in record.get("attachments_analysis") or [] if a.get("encrypted")
    ]
    if encrypted:
        names = ", ".join(
            a.get("filename") or f"attachment[{a['index']}]" for a in encrypted
        )
        recovered = sum(1 for a in encrypted if a.get("password_recovered"))
        detail = (
            f"{len(encrypted)} encrypted attachment(s): {names}"
            + (f" ({recovered} unlocked with a password from the message)"
               if recovered else " (no password in the message -- unanalyzable)")
        )
        signals["encrypted_attachment"] = detail

    # --- PDF-borne lure ---------------------------------------------------
    # The attachment IS the attack: coercive lure text inside the document and
    # a link annotation pointing at an already-flagged domain.  Distinct from
    # phishing_intent + malicious_reputation firing separately, because those
    # can come from a clean body and an unrelated link; this attributes both
    # to one document, which is what an attachment-borne lure looks like.
    pdf_lures = _pdf_lure_hits(record, bad_domains)
    if pdf_lures:
        detail = "; ".join(
            f"{name}: {', '.join(domains)}" for name, domains in pdf_lures
        )
        signals["pdf_malicious_content"] = f"PDF lure text + flagged link ({detail})"

    suspicious_mimes = sum(
        1 for a in record.get("attachments_analysis") or []
        if a.get("mimetype_mismatch_severity") == "suspicious"
    )
    if suspicious_mimes:
        signals["mime_mismatch_suspicious"] = f"{suspicious_mimes} attachment(s) mislabeled"

    invisible = (record.get("nlp") or {}).get("invisible_text") or {}
    if invisible.get("hidden_text"):
        signals["hidden_text"] = "hidden text (display:none/opacity:0)"
    if invisible.get("same_color_text"):
        signals["same_color_text"] = "same-color text"
    # Only an invisible character *between two alphanumerics* is evasion:
    # bulk-mail templates pad hidden blocks with zero-width runs, which
    # measures the mailer's layout rather than the sender's intent.
    if invisible.get("word_split_chars", 0) > 0:
        signals["invisible_chars"] = "invisible unicode chars"
    if invisible.get("hidden_payload_blob"):
        signals["hidden_payload_blob"] = "encoded payload in hidden block"
    if invisible.get("entity_invisible_chars", 0) > 0:
        signals["entity_obfuscation"] = "entity-encoded invisible chars"

    if ((nlp.get("sentiment") or {}).get("phishing_intent")):
        signals["phishing_intent"] = "urgency/threat/reward/code/receipt lexicon hit"

    obf = nlp.get("header_obfuscation") or {}
    if obf.get("header_obfuscation_chars"):
        signals["header_obfuscation"] = (
            f"{obf['header_obfuscation_chars']} combining/bidi chars in "
            + (", ".join(obf.get("fields") or []) or "headers")
        )

    homoglyphs = nlp.get("unicode_homoglyphs") or {}
    if homoglyphs.get("unicode_homoglyphs_chars"):
        signals["unicode_homoglyphs"] = (
            f"{homoglyphs['unicode_homoglyphs_chars']} homoglyph chars in "
            + (", ".join(homoglyphs.get("fields") or []) or "text")
        )


    # Explicitly-unauthenticated mail: every result absent ("none" or an
    # empty field -- no Authentication-Results header at all parses to
    # empty strings).  "any one is none" would fire on ESP newsletters
    # (spf=pass but dkim/dmarc none for the mailing domain); all-none is
    # the safe rule.
    auth_results = [
        (record.get(key) or "").strip().lower()
        for key in ("spf_result", "dkim_result", "dmarc_result")
    ]
    if all((not a) or a.startswith("none") for a in auth_results) \
            and _era_allows(record, "missing_auth"):
        signals["missing_auth"] = "SPF/DKIM/DMARC all absent"

    stats = record.get("body_stats") or {}
    if stats.get("plain_len", 10 ** 9) < 50 and stats.get("remote_images", 0) >= 1:
        signals["image_only_email"] = "no readable text, remote image only"
    if stats.get("image_map_areas"):
        signals["image_map_hotspot"] = f"{stats['image_map_areas']} image-map hotspot(s)"

    shorteners = sorted(
        {u.get("etld1") for u in url_checks if (u.get("etld1") or "") in _SHORTENER_HOSTS}
    )
    if shorteners:
        signals["url_shortener"] = "shortener host " + ", ".join(shorteners)

    # Garbled names: numeric/alphabetic DGA domains and machine-generated
    # local parts.  Checked over sender, return-path, reply-to domains and
    # URL hosts; local parts only on from/reply-to here (a garbled
    # return-path local part is its own low-weight signal, see
    # "garbled_returnpath" below).  Replaces the old numeric-only
    # first-label check, which missed alphabetic garble (SDRPVYJBFSJX...)
    # and never inspected local parts (reply-UN40E3N9E0R7...).
    dga = ""
    for host in (record.get("from_address"), record.get("return_path"),
                 record.get("reply_to")):
        value = host or ""
        if isinstance(value, list):
            value = value[0] if value else ""
        dga = _garbled_domain(value)
        if dga:
            break
    if not dga:
        for url in record.get("urls") or []:
            dom = registrable_domain(url)
            # Skip URL artifacts that are not real hosts (tel:, Google
            # Fonts query fragments, template placeholders).
            if dom and "." in dom and not dom.startswith(("tel", "http")):
                dga = _garbled_domain(dom)
            if dga:
                break
    if dga:
        signals["dga_domain"] = f"garbled domain {dga}"
    else:
        for field in ("from_address", "reply_to"):
            value = record.get(field) or ""
            if isinstance(value, list):
                value = value[0] if value else ""
            local = _local_part(value)
            low = local.lower()
            if (local and local not in _GIBBERISH_WHITELIST
                    and "+" not in low
                    and not _ESP_LOCAL_PART_RE.match(low)
                    and not _PERSONAL_LOCAL_PART_RE.match(low)
                    and any(_garbled_segment(seg) for seg in low.split("-"))):
                signals["dga_domain"] = f"garbled local part {local}"
                break

    # Machine-garbled Return-Path local part ("38qf6ZA4KC1sGHMB8R-..." on
    # chime-notifications.bounces.google.com): a bounce/relay id shape on a
    # non-ESP shape.  Low weight -- ~10% of the corpus carries one, and most
    # are legitimate mailing infrastructure; meaningful only in combination.
    rp_local, rp_garbled = _garbled_local_part(record.get("return_path"))
    # List bounce addresses ("list-admin@lists.example.org") are machine-named
    # by design; skip the garble check for list-distributed mail.  Same for an
    # ESP bounce domain: relay ids are machine-named by design there too, and
    # Amazon SES/Google bounce local parts are pure base-ish gibberish.
    if rp_garbled and not is_list and not _is_esp_domain(path_dom):
        signals["garbled_returnpath"] = f"garbled return-path local part {rp_local}"

    flags = record.get("flags") or {}
    if flags.get("ip_urls"):
        signals["ip_url"] = f"{flags['ip_urls']} bare-IP URL(s)"
    if flags.get("invalid_certs") and _era_allows(record, "invalid_cert"):
        signals["invalid_cert"] = f"{flags['invalid_certs']} invalid cert(s)"

    if flags.get("insecure_http_urls") and _era_allows(record, "insecure_http"):
        signals["insecure_http"] = f"{flags['insecure_http_urls']} http URL(s)"

    qr = any(
        (a.get("ocr") or {}).get("codes")
        or any(o.get("codes") for o in a.get("doc_image_ocr") or [])
        for a in record.get("attachments_analysis") or []
    )
    if qr:
        signals["qr_code"] = "QR/barcode code in attachment"

    # Phishing-classifier verdict (cybersectony DistilBERT).  The model is
    # English-tuned, so a weak phishing call on non-English text is skipped;
    # a high-confidence call (>= 0.9) is trusted in any language -- the
    # classifier is phishing-specific, unlike the old SST-2 sentiment gate.
    # Skipped entirely when the model was unavailable.
    sentiment = nlp.get("sentiment") or {}
    if sentiment.get("phishing") and not sentiment.get("error"):
        score_val = sentiment.get("score") or 0.0
        if (sentiment.get("reliable", True) or score_val >= 0.9) \
                and _corroborates(signals):
            signals["model_phishing"] = (
                f"classifier: {sentiment.get('label', '')} "
                f"(score {sentiment.get('score', '')})"
            )

    # Public-hosting lure destinations.  Weight 1.5, corroboration only: legit
    # businesses do use github.io / netlify pages, and the brand-invoked
    # variant of this signal (brand_public_hosting) was removed -- it required
    # GLiNER entities and never fired once in 3,000 corpus messages, so it was
    # a hard-verdict trigger that could not trigger.  Matched on the URL
    # hostname (so drive.google.com hits even though its eTLD+1 is
    # google.com), falling back to the recorded etld1.
    hosting_hits = sorted(
        {u.get("etld1") or ""
         for u in url_checks
         if _host_is_in(u.get("url") or "", _PUBLIC_HOSTING_DOMAINS)
         or (u.get("etld1") or "") in _PUBLIC_HOSTING_DOMAINS}
    )
    if hosting_hits:
        signals["public_hosting_url"] = "public hosting host " + ", ".join(hosting_hits)

    vps_hits = sorted(
        {u.get("etld1") or ""
         for u in url_checks
         if _host_is_in(u.get("url") or "", _VPS_HOSTING_DOMAINS)
         or (u.get("etld1") or "") in _VPS_HOSTING_DOMAINS}
    )
    if vps_hits:
        signals["vps_hosting_url"] = "VPS/cloud host " + ", ".join(vps_hits)

    # Same webmail domain, different local part between From and Return-Path:
    # the visible sender is not the account that sent the mail (compromised
    # or throwaway account relay).  "MR. MUSA" <x@gmail.com> bouncing via
    # wj688074@gmail.com.  Two different local parts alone are normal
    # (marketing lists send via a second account), so this only fires with
    # brand/lure context: a brand entity invoked, coercive lexicon intent,
    # or a brand display name.
    from_addr = _first_address(record.get("from_address"))
    path_addr = _first_address(record.get("return_path"))
    if ("@" in from_addr and "@" in path_addr
            and _local_part(from_addr) and _local_part(path_addr)):
        from_local, from_dom = from_addr.rsplit("@", 1)
        path_local, path_dom = path_addr.rsplit("@", 1)
        from_dom, path_dom = from_dom.strip().lower(), path_dom.strip().lower()
        if (from_dom == path_dom
                and from_dom in _WEBMAIL_DOMAINS
                and from_local.strip().lower() != path_local.strip().lower()):
            # Fire only with brand/lure context: a brand/company entity whose
            # name appears as its own word in the display name -- the sender
            # presenting itself as the brand (the subject is discussion
            # content, see _brand_in_identity) -- or coercive lexicon intent.
            context_text = record.get("from_display") or ""
            entities = ((nlp.get("entities") or {}).get("entities")) or []
            brand_in_context = any(
                re.search(r"(?<![a-z])" + re.escape(e.get("text") or "") + r"(?![a-z])",
                          context_text, re.IGNORECASE)
                for e in entities
                if e.get("label") in _BRAND_LABELS and (e.get("text") or "").strip()
            )
            if brand_in_context \
                    or (nlp.get("sentiment") or {}).get("phishing_intent"):
                signals["webmail_localpart_mismatch"] = (
                    f"{from_dom}: {from_local.strip()} vs {path_local.strip()}"
                )

    # Brand invoked while the sender/return-path sits on a free webmail
    # domain: legitimate brands do not send from gmail.com.  Requires an
    # exact brand match (substring brands like "apple" inside "pineapple"
    # are too weak) and skips the case where the sender domain already
    # matches the brand (brand's own domain IS a webmail domain -- rare).
    entities = ((nlp.get("entities") or {}).get("entities")) or []
    brands = [
        e.get("text", "") for e in entities
        if e.get("label") in _BRAND_LABELS and (e.get("text") or "").strip()
    ]
    sender_is_webmail = sender_dom in _WEBMAIL_DOMAINS or path_dom in _WEBMAIL_DOMAINS
    if brands and sender_is_webmail:
        for brand in brands:
            if entity_domain_match(brand, sender_dom or path_dom) == "exact":
                continue  # sender domain already IS the brand's domain
            if entity_domain_match(brand, sender_dom) == "exact" \
                    or entity_domain_match(brand, path_dom) == "exact":
                continue
            # Only fire when the brand name is a word of its own in the
            # display name -- the sender claiming to BE the brand -- not a
            # substring of an unrelated word, and not a subject topic.
            display = (record.get("from_display") or "")
            if display.strip() and re.search(
                r"(?<![a-z])" + re.escape(brand) + r"(?![a-z])",
                display, re.IGNORECASE,
            ):
                signals["brand_webmail"] = (
                    f"brand '{brand}' invoked, sender on webmail domain"
                )
                break

    # --- Microsoft-filter corroboration (sample-11 class) ---------------
    # Microsoft's own verdict headers (SCL/BCL, junk-folder routing) record the
    # receiving infrastructure's decision, not the attacker's.  Trusted as
    # corroboration; excluded from HARD_PHISHING_SIGNALS for that reason.
    scl, bcl, junk_routed = _ms_junk_headers(record)
    if scl >= _SCL_JUNK_THRESHOLD or bcl >= _BCL_JUNK_THRESHOLD or junk_routed:
        signals["microsoft_junk_routed"] = (
            f"Microsoft junk verdict: SCL={scl} BCL={bcl}"
            + (" junk-routed" if junk_routed else "")
        )

    # --- DKIM unsigned ---------------------------------------------------
    # dkim=none ("message not signed") is weak on its own: legitimate
    # newsletters and small senders often skip DKIM.  Corroborating only.
    if (record.get("dkim_result") or "").strip().lower().startswith("none"):
        signals["dkim_unsigned"] = "message not DKIM-signed"

    # --- Sender domain vs body content mismatch --------------------------
    # The sender claims to be a domain (123gereedschap.nl: a hardware
    # store) but the body is unrelated affiliate/adult spam.  Only fires on
    # explicit-content keyword hits, so ordinary marketing mail is safe.
    content_text = " ".join(filter(None, [
        record.get("body") or "", record.get("body_html") or "",
    ]))
    # Explicit-content words also occur in ordinary news/list prose ("adult",
    # "explicit", "sex" in a discussion thread), so require a denser hit set
    # and skip list-distributed mail, where the topic is the subscribers'
    # choice rather than the sender's pitch.
    explicit_hits = _explicit_content_hits(content_text)
    if explicit_hits >= 3 and sender_dom and not is_list:
        signals["sender_domain_content_mismatch"] = (
            f"sender {sender_dom} sends explicit/adult content"
        )

    # --- List-Unsubscribe domain mismatch --------------------------------
    # A real merchant's unsubscribe points at its own domain (or its ESP).
    # Affiliate spam ops route unsubscribes through unrelated third-party
    # domains (black.systembus.co, creativeforu.cam).
    unsub_doms = _unsubscribe_domains(record)
    offsite = [d for d in unsub_doms
               if sender_dom and d != sender_dom
               and not d.endswith("." + sender_dom)]
    # RFC 2369 puts List-Unsubscribe on the list server's own domain; that is
    # list infrastructure, not an off-site unsubscribe operation.
    if offsite and not is_list:
        signals["unsubscribe_domain_mismatch"] = (
            "unsubscribe on " + ", ".join(sorted(set(offsite)))
            + f" (sender {sender_dom})"
        )

    # --- No reverse DNS on the sending mail server -----------------------
    # Legitimate mail servers have PTR records; the collector's own
    # "No reverse DNS ... +100 Spam score" annotation is the evidence.
    headers = record.get("headers") or {}
    if re.search(r"no reverse dns",
                 _header_lookup(headers, "reversedns"), re.IGNORECASE):
        signals["no_reverse_dns"] = "no reverse DNS on sending mail server"

    # --- Body is only a URL -------------------------------------------------
    # The link IS the message: classic lure delivery with no surrounding
    # text (sample-127's drive.google.com/file/.../preview body).
    body_text = (record.get("body") or "").strip()
    if re.fullmatch(r"https?://[^\s]+", body_text):
        signals["bare_lure_url"] = "body is only a URL"

    # --- Sender on a public-hosting platform --------------------------------
    # Free-tier hosting as the SENDER domain (not just a URL destination):
    # a disposable firebaseapp.com project sending "noreply" mail is
    # phishing infrastructure (sample-148).
    if sender_dom and _host_is_in(
            record.get("from_address") or "", _PUBLIC_HOSTING_DOMAINS):
        signals["public_hosting_sender"] = f"sender on public hosting {sender_dom}"

    # --- Date later than the first Received hop ------------------------------
    # The sender's clock is wrong on purpose (SpamAssassin's
    # DATE_IN_FUTURE); sample-195's Date is ~16h past its Received chain.
    # List hops add their own clock skew on top of the sender's Date.
    if not is_list and _date_in_future(record):
        signals["date_in_future"] = "Date header later than first Received hop"

    score = round(sum(_weights()[name] for name in signals), 2)
    override = "brand_lookalike_domain" in signals and "phishing_intent" in signals
    if (
        override
        or score >= PHISHING_THRESHOLD
        or any(name in HARD_PHISHING_SIGNALS for name in signals)
    ):
        verdict = "phishing"
    elif score >= SUSPICIOUS_THRESHOLD or any(
            name in SUSPICIOUS_FLOOR_SIGNALS for name in signals):
        verdict = "suspicious"
    else:
        verdict = "benign"

    record["risk"] = {
        "score": score,
        "verdict": verdict,
        "signals": list(signals),
        "reasons": [f"{name}: {detail}" for name, detail in signals.items()],
    }
    return record