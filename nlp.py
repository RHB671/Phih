"""NLP enrichment for parsed .eml records: language, entities, sentiment, evasion.

Pipeline per email (all models built lazily once, then reused):

1. ``strip_html_syntax`` removes script/style/markup from the body, keeping
   readable text (and link hrefs) for analysis.
2. Language identification via the vendored ``langid.py`` (97 languages,
   naive-Bayes over character n-grams; fast and markup-insensitive).
3. Named-entity extraction with GLiNER (``urchade/gliner_small``, zero-shot
   labels: brand, company, person, url, email, phone), used directly without
   spaCy.  GLiNER is language-independent, so one model instance serves every
   language langid can detect.
4. Sentiment/intent via ``distilbert-base-uncased-finetuned-sst-2-english``
   on CPU (66 MB, ~10 ms/email batched).  SST-2 is English-tuned; for other
   languages the score is reported with ``reliable: false``.  Phishing-intent
   signals (urgency, threats, reward lures, authority impersonation) are a
   separate lexicon-based flag set, because sentiment polarity alone does not
   capture malicious intent; ``phishing_intent`` aggregates the coercive ones
   (authority mentions alone are too weak: brands appear in legit mail).  The
   lexicon also scans the subject line, where lures keep their hook.
5. Evasion detection on the raw body source (``detect_invisible_text``):
   invisible Unicode (zero-width chars, soft hyphens, entity-encoded forms),
   same-color text, hidden text (display:none / visibility:hidden /
   opacity:0), and zero-size text (font-size:0, zero-dimension clipping,
   large negative offsets, clip:rect), plus combining-mark/bidi obfuscation in
   the From/Subject/Reply-To headers (``detect_header_obfuscation``).

All failures degrade gracefully into the returned dict's "error" fields;
nothing is raised.  Set PHIH_NO_NLP=1 to skip model loading entirely
(useful for tests and quick batch runs).  PHIH_MODEL_CACHE pins the
Hugging Face download cache directory so runs share one cache, and
PHIH_OFFLINE=1 loads models from that cache only (no network).
"""

import html as html_lib
import logging
import math
import os
import re
import warnings
from collections import Counter

import langid

log = logging.getLogger(__name__)

# GLiNER's processor warns (UserWarning) whenever it truncates an over-long
# sentence; extract_entities chunks below the model limit instead, so the
# warning is pure noise here.
warnings.filterwarnings("ignore", category=UserWarning, module=r"gliner")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

GLINER_MODEL = "urchade/gliner_small"
GLINER_LABELS = ["brand", "company", "person", "url", "email", "phone"]
GLINER_THRESHOLD = 0.4
# Phishing-specific classifier (replaces the old SST-2 sentiment model): a
# DistilBERT fine-tuned on labeled email/URL text.  The repo ships no
# id2label names, so the model card's label order is hardcoded below.
PHISHING_MODEL = "cybersectony/phishing-email-detection-distilbert_v2.4.1"
PHISHING_LABELS = (
    "legitimate_email", "phishing_email", "legitimate_url", "phishing_url",
)

# Model download cache (read at import, before any model load).  HF already
# caches under ~/.cache/huggingface; PHIH_MODEL_CACHE pins the cache to a
# specific directory (project-local, volume-mounted, ...) so every run and
# every entry point shares it, and PHIH_OFFLINE=1 forbids network access so
# models are loaded from the cache only.
_MODEL_CACHE = os.environ.get("PHIH_MODEL_CACHE", "").strip()
if _MODEL_CACHE:
    os.environ.setdefault("HF_HOME", _MODEL_CACHE)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(_MODEL_CACHE, "hub"))
if os.environ.get("PHIH_OFFLINE") == "1":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Entities we keep per label (brands are the phishing-relevant ones).
_MAX_ENTITIES_PER_LABEL = 20

# --------------------------------------------------------------------------
# 1. Strip code/markup syntax from the body
# --------------------------------------------------------------------------

_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|head|meta|link|title)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_NL_RE = re.compile(r"\n\s*\n\s*")

# Zero-width / bidi-override / word-joiner / BOM characters used to fragment
# words and defeat blocklists and naive text mining.
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\u2060\u2061-\u2064\ufeff]")
_SOFT_HYPHEN_RE = re.compile("\u00ad")
# Combined class (soft hyphen + zero-width family) used for stripping; the
# two sub-classes are counted separately by detect_invisible_text.
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\u2061-\u2064\ufeff]"
)

# Same-color text: markup that renders text invisible (white or transparent
# span/font against a white background).
_INVISIBLE_TAGS_RE = re.compile(
    r"<(span|font)\b[^>]*color\s*:\s*(?:#(?:fff(?:fff)?|ffffff)|white|transparent)"
    r"[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)

# Text containers whose inline style can hide their content.
_TEXT_TAGS = r"span|font|div|p|a|td|th|li|b|i|em|strong|small|big|label|code|pre"

# Hidden text: display:none / visibility:hidden / opacity:0 wrappers around
# real content (closing tag must match and content must be non-empty).
_HIDDEN_STYLE_RE = re.compile(
    rf"<({_TEXT_TAGS})\b[^>]*\bstyle\s*=\s*[\"'][^\"']*?"
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?![.\d]))"
    rf"[^\"']*[\"'][^>]*>(.*?)</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
# Zero-size text: font-size:0 around real content (0.5em and friends excluded).
_ZERO_FONT_RE = re.compile(
    rf"<({_TEXT_TAGS})\b[^>]*\bstyle\s*=\s*[\"'][^\"']*?"
    r"font-size\s*:\s*0+(?:\.0+)?(?![.\d])"
    rf"[^\"']*[\"'][^>]*>(.*?)</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
# Zero-dimension clipping: a container collapsed via width/height/max-height:0
# together with overflow:hidden (order-independent lookaheads in the style).
_CLIP_BOX_RE = re.compile(
    rf"<({_TEXT_TAGS})\b[^>]*\bstyle\s*=\s*[\"']"
    r"(?=[^\"']*(?:width|height|max-height)\s*:\s*0+(?:\.0+)?(?![.\d]))"
    r"(?=[^\"']*overflow\s*:\s*hidden)"
    rf"[^\"']*[\"'][^>]*>(.*?)</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
# Large negative offsets pushing content off-screen (classic image-replacement
# trick: text-indent:-9999px / left:-9999px).
_OFFSCREEN_RE = re.compile(
    rf"<({_TEXT_TAGS})\b[^>]*\bstyle\s*=\s*[\"'][^\"']*?"
    r"(?:text-indent|left|top|right|bottom|margin-(?:left|right|top|bottom))\s*:\s*"
    r"-(?:[5-9]\d{{2,}}|\d{{4,}})(?:px|pt|em)"
    rf"[^\"']*[\"'][^>]*>(.*?)</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
# Legacy screen-reader hiding: clip:rect(0...).
_CLIP_RECT_RE = re.compile(r"\bclip\s*:\s*rect\s*\(\s*0\b", re.IGNORECASE)

# Bulk-mail template scaffolding that hides content by design and is not an
# evasion tell: preview-text snippets (`.mcnPreviewText`, `.preheader`),
# Gmail's `dys-ph`/`dys-mobile` padding, and 1x1 open-tracking pixels.
# Measured on the corpus: preheader/preview classes appear in 70% of benign
# bulk mail vs 4% of phishing; counting them as evasion is what made
# invisible_chars fire on 41% of benign mail and 0% of phishing.
_TEMPLATE_HIDDEN_RE = re.compile(
    r"preheader|previewtext|dys-ph|dys-mobile|yshortcuts|element-closed", re.I
)
_TRACKING_PIXEL_RE = re.compile(
    r"""width\s*=\s*["']?1\b|height\s*=\s*["']?1\b|/open/|\.gif""", re.I
)

# An invisible character *between two alphanumeric characters* fragments a
# word ("PayP\u200bal"), which is the actual evasion technique: it splits a
# blocked term past keyword filters while staying readable.  Padding runs
# ("  \u034f  \u034f ") never do this, so requiring flanking alphanumerics is
# what separates attack from template.  Measured: 0% of benign vs 1.3% of
# phishing carry one in *visible* text, versus 22%/12% counting padding.
_WORD_SPLIT_RE = re.compile(
    r"[0-9A-Za-z][\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\u2061-\u2064"
    r"\ufeff\u034f][0-9A-Za-z]"
)

# A hidden block holding nothing but one long opaque blob is an encoded
# payload, not text (sample-10002.eml hides 213,600 chars of base64 that
# decode to high-entropy binary).  Measured: 62% of phishing vs 0% benign --
# the strongest single discriminator in this family.
_HIDDEN_BLOB_RE = re.compile(r"^[A-Za-z0-9+/=\s]{5000,}$")
_HIDDEN_BLOB_ENTROPY = 5.9  # bits/character; random data is >5.9, prose ~4.5

# Below this many readable characters a hidden block is punctuation, an
# emoji or layout debris rather than concealed prose (Gmail's "  ·  "
# separator span hides 1 character; a lure hides a sentence).
_HIDDEN_MIN_READABLE = 12

# Numeric character references (&#8203;, &#x200B;) — entity-encoded tricks.
_NUM_ENTITY_RE = re.compile(r"&#(?:[xX][0-9a-fA-F]+|\d+);")


# A block counts as concealing something only if it hides word characters:
# padding runs, "\u00b7" separators and emoji are not prose.  Counting words
# sidesteps the invisible-character list entirely -- U+034F and friends are
# absent from _INVISIBLE_CHARS_RE and match no whitespace class, so a
# padding-only block otherwise reads as content.
_WORD_CHARS_RE = re.compile(r"\w")


def _readable_len(content):
    """Number of word characters in *content*, markup and entities removed.

    A hidden block only hides something if it holds characters a reader
    would have seen.  Bulk-mail templates fill hidden blocks with
    invisible-character padding and layout separators (``str.strip`` keeps
    ``U+034F``/``U+200B``, so a padding-only block looked like content).
    """
    text = html_lib.unescape(_TAG_RE.sub(" ", content))
    return len(_WORD_CHARS_RE.findall(text))


def _decode_numeric_entity(entity):
    """The single character a numeric character reference denotes, or ""."""
    body = entity[2:-1]
    try:
        code = int(body[1:], 16) if body[:1] in "xX" else int(body)
    except ValueError:
        return ""
    if not 0 <= code <= 0x10FFFF:
        return ""
    return chr(code)


def _hidden_block_kinds(source):
    """Classify the content of every display:none/opacity:0 block.

    Bulk mail hides things by design (preview snippets, Gmail layout padding,
    1x1 tracking pixels), so a hidden block only means something when its
    content is real prose or an opaque encoded payload.  Returns the set of
    meaningful kinds present: "text", "blob", "offscreen".
    """
    kinds = set()
    for rx, offscreen in ((_HIDDEN_STYLE_RE, False), (_ZERO_FONT_RE, False),
                          (_CLIP_BOX_RE, False), (_OFFSCREEN_RE, True)):
        for m in rx.finditer(source):
            content = m.group(2)
            if not content.strip():
                continue
            tag = m.group(0)[:300]
            if _TEMPLATE_HIDDEN_RE.search(tag) or _TRACKING_PIXEL_RE.search(tag):
                continue
            blob = re.sub(r"\s", "", content)
            readable = _readable_len(content)
            if _HIDDEN_BLOB_RE.match(blob):
                counts = Counter(blob)
                entropy = -sum(
                    n / len(blob) * math.log2(n / len(blob))
                    for n in counts.values()
                )
                if entropy > _HIDDEN_BLOB_ENTROPY and len(counts) > 50:
                    kinds.add("blob")
                continue
            if readable < _HIDDEN_MIN_READABLE:
                continue
            if offscreen:
                kinds.add("offscreen")
            else:
                kinds.add("text")
    if _CLIP_RECT_RE.search(source):
        kinds.add("text")
    return kinds


def detect_invisible_text(source):
    """Phishing-evasion indicators found in the raw email body source.

    Families detected, all documented anti-analysis tricks:

    1. Word-splitting invisible Unicode: an invisible character between two
       alphanumeric characters ("PayP\\u200bal") splits a blocked term past
       keyword filters while staying readable.  This is the only form that
       matters: bulk-mail templates pad hidden blocks with zero-width runs
       (22% of benign mail vs 12% of phishing), so counting invisible
       characters anywhere inverts the signal.  zero_width_chars and
       soft_hyphens are still reported over visible text for detail; the
       evasion signal keys on word_split_chars.
    2. Same-color text: white/transparent span/font — instructions hidden
       from human readers while keyword filters still see the words.
    3. Hidden text: display:none / visibility:hidden / opacity:0 wrappers
       around real content, excluding template scaffolding (preview-text
       snippets, layout padding, tracking pixels).
    4. Hidden payload blob: a hidden block holding one long high-entropy
       base64/hex blob is an encoded payload, not prose (62% of phishing,
       0% of benign in the corpus).

    font-size:0 / zero-dimension clipping containers are deliberately NOT
    reported: measured on 54 benign vs 50 phishing they fired *more* on
    benign mail (59% vs 22%, lift 0.37x), because bulk senders collapse
    layout scaffolding by design.  An inverted signal is worse than none.

    5. HTML entity obfuscation: entity_invisible_chars counts numeric
       references decoding to invisible characters; numeric_entities counts
       all numeric references (a high ratio to text length suggests
       letter-level obfuscation such as P&#97;ypal).

    Returns a dict of counters/booleans; never raises.
    """
    result = {
        "zero_width_chars": 0,
        "soft_hyphens": 0,
        "word_split_chars": 0,
        "same_color_text": False,
        "hidden_text": False,
        "hidden_payload_blob": False,
        "entity_invisible_chars": 0,
        "numeric_entities": 0,
    }
    if not source:
        return result

    # Count invisible characters over visible text only: template padding
    # lives inside hidden blocks, and counting it there measures the mailer's
    # layout conventions rather than the sender's intent.
    decoded = html_lib.unescape(source)
    visible = _HIDDEN_STYLE_RE.sub(" ", decoded)
    result["zero_width_chars"] = len(_ZERO_WIDTH_RE.findall(visible))
    result["soft_hyphens"] = len(_SOFT_HYPHEN_RE.findall(visible))
    result["word_split_chars"] = len(_WORD_SPLIT_RE.findall(visible))

    result["same_color_text"] = bool(_INVISIBLE_TAGS_RE.search(source))

    kinds = _hidden_block_kinds(source)
    result["hidden_text"] = "text" in kinds or "offscreen" in kinds
    result["hidden_payload_blob"] = "blob" in kinds

    refs = _NUM_ENTITY_RE.findall(source)
    result["numeric_entities"] = len(refs)
    result["entity_invisible_chars"] = sum(
        1 for ref in refs
        if _INVISIBLE_CHARS_RE.match(_decode_numeric_entity(ref))
    )
    return result


def strip_html_syntax(body):
    """Readable text from an HTML (or plain-text) email body.

    Drops script/style/head blocks entirely, turns block-level tags into
    newlines, keeps <a> href values (phishing lures hide the real target
    behind link text), unescapes entities, and collapses whitespace.

    Invisible Unicode (zero-width chars, soft hyphens) is stripped *before*
    entity unescaping so literal control characters in the source are caught
    too (numeric entities like &#8203; are decoded afterwards and caught by
    detect_invisible_text on the raw source instead).
    """
    if not body:
        return ""
    text = _SCRIPT_STYLE_RE.sub(" ", body)
    # Strip invisible Unicode from the raw source, before any unescaping.
    text = _INVISIBLE_CHARS_RE.sub("", text)
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(text, "lxml")
        for tag in soup.find_all(["br", "p", "div", "tr", "li", "h1", "h2",
                                  "h3", "h4", "h5", "h6", "table"]):
            tag.insert_before("\n")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if isinstance(href, list):
                href = " ".join(href)
            href = str(href).strip()
            if href and not href.lower().startswith(("mailto:", "cid:", "#")):
                a.insert_after(f" [{href}] ")
        text = soup.get_text(" ")
    except Exception as exc:  # malformed markup: regex fallback
        log.debug("bs4 strip failed, regex fallback: %s", exc)
        text = _TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    # Any invisible chars reintroduced by entity decoding (&#8203; etc.) are
    # stripped here too; detect_invisible_text flags them on the raw source
    # before this happens.
    text = _INVISIBLE_CHARS_RE.sub("", text)
    text = _WS_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# 2. Language identification (vendored langid.py)
# --------------------------------------------------------------------------

class _LangId:
    # langid is a character n-gram model: very short inputs (a signature,
    # a number) are classified with near-zero information.  Below this many
    # characters we report "und" rather than a misleading guess.
    MIN_CONFIDENT_CHARS = 40

    # Bodies that are mostly random tokens (spam junk, encrypted payloads,
    # base64 blobs) get arbitrary language guesses.  Two filters:
    # 1. non-alphanumeric noise ratio, and
    # 2. word structure: real prose has short words separated by spaces;
    #    random token soup has long alphanumeric runs with no spaces.
    MIN_PROSE_RATIO = 0.75
    MAX_AVG_WORD_LEN = 20
    _PROSE_CHARS = re.compile(r"[A-Za-zÀ-ÿ0-9\s]")
    _WORD_RE = re.compile(r"\S+")

    def _load(self):
        """The langid module imported at the top of this file."""
        return langid

    def _is_prose(self, text):
        sample = text[:5000]
        if not sample:
            return False
        letters = sum(1 for c in sample if self._PROSE_CHARS.match(c))
        if letters / len(sample) < self.MIN_PROSE_RATIO:
            return False
        words = self._WORD_RE.findall(sample)
        if not words:
            return False
        avg_len = sum(len(w) for w in words) / len(words)
        return avg_len <= self.MAX_AVG_WORD_LEN

    def classify(self, text):
        """(lang_code, confidence) or ("", 0.0) when unavailable/empty.

        Returns ("und", score) for texts too short or too garbled to
        identify reliably.
        """
        langid = self._load()
        if langid is None or not text or not text.strip():
            return "", 0.0
        stripped = text.strip()
        if len(stripped) < self.MIN_CONFIDENT_CHARS or not self._is_prose(stripped):
            return "und", 0.0
        try:
            # Classify on a bounded prefix: long marketing bodies with heavy
            # boilerplate/emoji skew the n-gram profile; the first few KB are
            # representative and keep the call fast.
            code, score = langid.classify(text[:2000])
            return code or "", float(score)
        except Exception as exc:
            log.debug("langid.classify failed: %s", exc)
            return "", 0.0


_LANGID = _LangId()

# --------------------------------------------------------------------------
# 3. GLiNER entity extraction (direct; no spaCy)
# --------------------------------------------------------------------------

class _GlinerNER:
    """Lazy GLiNER model: language-independent, built once and reused.

    ``load_tokenizer=True`` is required for checkpoints whose tokenizer vocab
    is larger than the model's (e.g. urchade/gliner_small: 128004 vs 128001);
    without the tokenizer, word embeddings cannot be resized and loading
    raises a size-mismatch RuntimeError.  Older gliner signatures without the
    kwarg fall back to the plain call.
    """

    def __init__(self):
        self._model = None
        self._failed = False

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        try:
            from gliner import GLiNER

            try:
                self._model = GLiNER.from_pretrained(GLINER_MODEL, load_tokenizer=True)
            except TypeError:
                self._model = GLiNER.from_pretrained(GLINER_MODEL)
        except Exception as exc:
            log.warning("GLiNER model unavailable: %s", exc)
            self._failed = True
        return self._model


_GLINER = _GlinerNER()

# GLiNER (BERT backbone) truncates any single sentence over ~384 tokens and
# warns about it.  Chunk the text into word-sized pieces well under that
# limit so nothing is silently dropped, and map chunk-local spans back to
# true character offsets.
_GLIMER_CHUNK_WORDS = 250
_GLIMER_CHUNK_OVERLAP_WORDS = 30


def _entity_chunks(text):
    """(start_offset, chunk_text) pieces under GLiNER's sentence limit."""
    words = text.split(" ")
    step = _GLIMER_CHUNK_WORDS - _GLIMER_CHUNK_OVERLAP_WORDS
    out = []
    pos = 0
    n = len(words)
    while pos < n:
        piece = words[pos:pos + _GLIMER_CHUNK_WORDS]
        chunk = " ".join(piece)
        # Character offset of the chunk's first word within the original text.
        start = sum(len(w) + 1 for w in words[:pos])
        out.append((start, chunk))
        if pos + _GLIMER_CHUNK_WORDS >= n:
            break
        pos += step
    return out


def extract_entities(text):
    """GLiNER entities: {"entities": [...], "error": ""}.

    Each entity: {"text", "label", "score", "start", "end"}.  GLiNER is
    language-independent, so no per-language pipeline is needed.  Long texts
    are chunked (with overlap) because GLiNER truncates over-long sentences;
    entity spans are mapped back to true offsets in *text*.
    """
    result = {"entities": [], "error": ""}
    if not text or not text.strip():
        return result
    model = _GLINER._load()
    if model is None:
        result["error"] = "entity model unavailable"
        return result
    try:
        found = []
        seen = set()
        for start, chunk in _entity_chunks(text):
            for pred in model.predict_entities(
                chunk, GLINER_LABELS, threshold=GLINER_THRESHOLD
            ):
                e_start = start + int(pred.get("start", 0))
                e_end = start + int(pred.get("end", 0))
                key = (e_start, e_end, pred.get("text", ""))
                if key in seen:
                    continue
                seen.add(key)
                found.append({
                    "text": pred.get("text", ""),
                    "label": pred.get("label", ""),
                    "score": round(float(pred.get("score", 1.0)), 3),
                    "start": e_start,
                    "end": e_end,
                })
        by_label = {}
        for ent in found:
            bucket = by_label.setdefault(ent["label"], [])
            if len(bucket) < _MAX_ENTITIES_PER_LABEL:
                bucket.append(ent)
        result["entities"] = [e for bucket in by_label.values() for e in bucket]
    except Exception as exc:
        log.debug("gliner entity extraction failed: %s", exc)
        result["error"] = f"entity extraction: {exc}"
    # Brand-lexicon safety net: glued-word OCR text defeats GLiNER's
    # tokenizer; the lexicon catches what it missed.
    lexicon_brands = _brand_entities(text)
    if lexicon_brands:
        have = {e.get("text", "").lower() for e in result["entities"]}
        result["entities"] = result["entities"] + [
            b for b in lexicon_brands if b["text"].lower() not in have
        ]
    return result


# --------------------------------------------------------------------------
# 3b. Brand lexicon (safety net for glued-word OCR text)
# --------------------------------------------------------------------------

# GLiNER misses brands in OCR text whose words are glued together
# ("BANCODOBRASILS.A"): its tokenizer can't segment them.  This lexicon
# matches well-known impersonation targets case-insensitively and without
# word boundaries, so "BANCODOBRASIL" and "Banco do Brasil" both hit.  Only
# brand/company names are listed -- generic words stay with GLiNER.
# Longest-first so no shorter entry shadows a longer one in the
# alternation (e.g. "banco do brasil" before "bb").
_BRAND_LEXICON = (
    "banco do brasil", "banco do brazil", "banco santander", "bradesco",
    "itau unibanco", "itau", "caixa economica", "santander", "nubank",
    "paypal", "apple", "amazon", "google", "microsoft", "netflix",
    "facebook", "instagram", "whatsapp", "twitter", "linkedin",
    "dhl express", "dhl", "fedex", "usps", "ups", "irs",
    "stripe", "coinbase", "binance", "metamask",
    "microsoft office", "office 365", "outlook", "onedrive",
    "wells fargo", "bank of america", "chase", "citi", "hsbc",
    "barclays", "lloyds",
)
_BRAND_LEXICON = tuple(sorted(_BRAND_LEXICON, key=len, reverse=True))
_BRAND_LEXICON_RE = re.compile(
    r"(?<![a-z])(?:" + "|".join(re.escape(b) for b in _BRAND_LEXICON) + r")(?![a-z])",
    re.IGNORECASE,
)
# Case-insensitive variant for the space-stripped OCR view: the lexicon
# itself is space/hyphen-free ("bancodobrasil"), matching glued runs like
# "BANCODOBRASIL" case-insensitively even without original spacing.
_BRAND_LEXICON_CI_RE = re.compile(
    r"(?:" + "|".join(
        re.escape(re.sub(r"[\s\-]", "", b)) for b in _BRAND_LEXICON
    ) + r")",
    re.IGNORECASE,
)
# URL / bare-host runs to mask before the lexicon scan: a brand name that
# only appears inside a URL (fonts.googleapis.com -> "google",
# www.paypal.com/login -> "paypal") is an infrastructure reference, not a
# brand invocation in prose.  Bare hosts are only masked when they end in a
# known TLD (same list as extract._BARE_HOST_TLD_RE) so glued OCR tokens
# like "BANCODOBRASILS.A" (.A is not a TLD) survive for the scans below.
_BRAND_URL_MASK_RE = re.compile(
    r"https?://[^\s\"'<>()\[\]]+"
    r"|www\.[a-z0-9\-]+(?:\.[a-z0-9\-]+)+(?:/[^\s\"'<>()\[\]]*)?"
    r"|\b[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)*\.(?:"
    r"com|net|org|br|info|biz|xyz|top|site|online|live|co|uk|us|ca|de|fr|"
    r"es|it|nl|pl|ru|cn|jp|io|app|me|tv|cc)\b",
    re.IGNORECASE,
)


def _brand_entities(text):
    """Brand/company entity list from the lexicon (deduped, case-folded).

    Returned in the same shape as GLiNER entities ("text", "label",
    "score", "start", "end") so score.brand_domain_signals can consume
    both without knowing where a brand came from.  Also scans a
    space-stripped view of the text so glued-word OCR ("BANCODOBRASIL")
    still matches; offsets are mapped back to the original text.  URL and
    bare-host runs are masked out first (brands inside URLs are infrastructure
    references, not prose invocations), and space-stripped hits must contain
    an uppercase letter in the original span (glued OCR brands are
    uppercase/title-case; lowercase prose substrings like "purchase" ->
    "chase" are not).
    """
    out = []
    seen = set()

    def add(brand, start, end):
        low = brand.lower()
        if not low or low in seen:
            return
        seen.add(low)
        out.append({
            "text": brand,
            "label": "brand",
            "score": 0.5,  # lexicon hits are lower-confidence than GLiNER
            "start": start,
            "end": end,
        })

    text = text or ""
    # Mask URL/bare-host runs with spaces (same length, so offsets stay
    # valid) before scanning; see _BRAND_URL_MASK_RE.
    text = _BRAND_URL_MASK_RE.sub(lambda m: " " * len(m.group(0)), text)
    for m in _BRAND_LEXICON_RE.finditer(text):
        span = m.group(0)
        # Word brands that double as ordinary English words ("ups", "irs",
        # "chase", "apple") only count as brand invocations when cased like
        # proper nouns; a lowercase prose hit ("the ups and downs", "apple
        # pie") is content, not an invocation.
        if not any(c.isupper() for c in span):
            continue
        add(span.strip(), m.start(), m.end())
    # Space-stripped, case-insensitive view: OCR glues words together and
    # may uppercase them ("BANCODOBRASIL").  Matching case-insensitively
    # over the stripped run finds the brand; map the span back to original
    # offsets via the per-character index (only non-space, non-hyphen
    # characters participate).
    stripped = re.sub(r"[\s\-]", "", text)
    index = [i for i, c in enumerate(text) if not c.isspace() and c not in "-"]
    if stripped:
        for m in _BRAND_LEXICON_CI_RE.finditer(stripped):
            s = index[m.start()] if m.start() < len(index) else 0
            e = index[m.end() - 1] + 1 if m.end() <= len(index) else len(text)
            span = text[s:e]
            # Glued-OCR brands are uppercase/title-case ("BANCODOBRASIL");
            # accidental substrings inside lowercase prose words ("purchase"
            # -> "chase", "maps" -> "ups", "citizen" -> "citi") are not brand
            # invocations.  Title-case prose brands are caught by the
            # boundary-anchored scan above anyway.
            if not any(c.isupper() for c in span):
                continue
            add(span, s, e)
    return out


# --------------------------------------------------------------------------
# 4. Sentiment / phishing-intent analysis
# --------------------------------------------------------------------------

# Lexicon signals tuned for phishing lures (not general sentiment).
_URGENCY_RE = re.compile(
    r"\b(urgent|immediately|right now|within \d+ (?:hour|day)s?|act (?:now|fast)|"
    r"expires? (?:today|now|soon)|last (?:chance|warning)|final notice|"
    r"24 hours|48 hours|don't (?:delay|wait)|hurry)\b",
    re.IGNORECASE,
)
_THREAT_RE = re.compile(
    r"\b(suspend(?:ed|ing)?|terminat(?:ed|e|ion)|deactivat(?:ed|e|ion)|"
    r"closing|locked|freeze[bn]?|blocked|unusual activit(?:y|ies)|"
    r"account (?:will be|is) (?:closed|locked)|"
    r"legal action|arrest|lawsuit|penalty|foreclos|"
    # Crypto/withdrawal lures: "confirm the withdrawal of funds",
    # "GO TO ACCOUNT", "funds will be released".
    r"confirm (?:the )?withdrawal|withdrawal of funds|"
    r"funds (?:will|can|shall) (?:be )?(?:released|frozen|held)|"
    r"go to (?:your )?account)\b",
    re.IGNORECASE,
)
_REWARD_RE = re.compile(
    # "received" gets its own negative lookahead: the benign bulk-mail
    # footer "You received this mail/email because ..." is not a lure.
    r"\b((?:you(?:'ve| have)? (?:won|been selected|been chosen|inherited))|"
    r"(?:you(?:'ve| have)? received (?!this (?:mail|email|message|newsletter|notice)))|"
    # "(claim|collect|get) your" alone fires on ordinary prose ("get your
    # hands on", "get your copy"); require a lure object after "your".
    r"(?:claim|collect|receive|get) your (?:prize|reward|gift|voucher|card|"
    r"cash|money|package|parcel|order|refund|bonus|winner|account|credit|"
    r"items?|documents?)\b|"
    r"gift card|lottery|prize|refund|"
    r"cash prize|\\$[\d,]+(?:\.\d+)?\s*(?:reward|prize|bonus)|winner|"
    # Crypto bonus lures ("BITCOIN BONUS", "0.22 BTC / $4050").
    r"(?:bitcoin|btc|eth|usdt|crypto)\s*(?:bonus|reward|prize))\b",
    re.IGNORECASE,
)
_AUTHORITY_RE = re.compile(
    r"\b(account|password|login|verify|verification|security alert|sign in|"
    r"update your|confirm your|bank|paypal|apple|amazon|microsoft|"
    r"dhl|fedex|ups|irs|tax|invoice|payment|billing)\b",
    re.IGNORECASE,
)
# Verification-code lures ("Your code is: 088980") and receipt/order lures
# ("OrderConfirmation:93345881", often with no space at all).
_CODE_RE = re.compile(
    r"\b(?:your code is|verification code|one[- ]time (?:password|code)|"
    r"security code|code:\s*\d{4,}|confirm (?:your )?(?:phone|email|device))\b",
    re.IGNORECASE,
)
_ORDER_RE = re.compile(
    r"\b(?:order\s*confirmation|payment received|invoice (?:attached|for)|"
    r"your order(?:\s+has\s+been)?\s+(?:confirmed|placed|shipped)|receipt for your)\b",
    re.IGNORECASE,
)

# Portuguese lure patterns.  The corpus is multilingual, and the reward/urgency
# lexicon above is English-only -- Portuguese bank lures ("restituicao",
# "valor disponivel", "clique aqui") scored clean.  No \b boundaries: OCR text
# glues words together ("CLIQUEAQUI", "Vocepossui") so word boundaries fail.
_PT_URGENCY_RE = re.compile(
    r"clique\s*aqui|acesse\s*agora|receba\s*agora|agora\s*mesmo|"
    r"prazo\s*de\s*\d+\s*horas|nao\s*perca|corra\s*contra\s*o\s*tempo",
    re.IGNORECASE,
)
_PT_THREAT_RE = re.compile(
    r"suspendid[oa]|bloquead[oa]|congelad[oa]|encerrad[oa]|"
    r"sacado|sua\s*conta\s*ser[aá]\s*(?:bloqueada|suspensa|encerrada)|"
    r"atividade\s*suspeita",
    re.IGNORECASE,
)
_PT_REWARD_RE = re.compile(
    r"restituic|restituicao\s*de\s*valores|reembolso|devolucao|"
    r"valor\s*disponivel|voce\s*(?:ganhou|recebeu|tem)\s*R\$|"
    r"ganhou\s*um\s*premio|R\$\s*[\d.,]+\s*(?:a\s*sua\s*disposic|disponiveis?|"
    r"para\s*sacar|em\s*sua\s*conta)",
    re.IGNORECASE,
)
_PT_AUTHORITY_RE = re.compile(
    r"(?:banco\s+(?:do\s+brasil|itau|bradesco|santander|caixa)|"
    r"cartao\s*de\s*credito|senha|verificacao|confirmacao\s*de\s*"
    r"(?:dados|conta|identidade))\b",
    re.IGNORECASE,
)


def _lexicon_intent(lex):
    """Coercive-lexicon flags for one text (body + subject source)."""
    return {
        "urgency": bool(_URGENCY_RE.search(lex)),
        "threat": bool(_THREAT_RE.search(lex)),
        "reward_lure": bool(_REWARD_RE.search(lex)),
        "code_lure": bool(_CODE_RE.search(lex)),
        "receipt_lure": bool(_ORDER_RE.search(lex)),
        "authority_impersonation": bool(_AUTHORITY_RE.search(lex)),
        # Portuguese patterns (see _PT_* definitions above).
        "urgency_pt": bool(_PT_URGENCY_RE.search(lex)),
        "threat_pt": bool(_PT_THREAT_RE.search(lex)),
        "reward_lure_pt": bool(_PT_REWARD_RE.search(lex)),
        "authority_impersonation_pt": bool(_PT_AUTHORITY_RE.search(lex)),
    }


def _intent_is_coercive(intent):
    """Authority mentions alone are too weak (brands appear in legit mail
    too); the coercive signals are what mark malicious intent."""
    return bool(
        intent["urgency"] or intent["urgency_pt"]
        or intent["threat"] or intent["threat_pt"]
        or intent["reward_lure"] or intent["reward_lure_pt"]
        or intent["code_lure"]
        or intent["receipt_lure"]
    )


# --------------------------------------------------------------------------
# 4b. Model-free header/body anomaly detection
# --------------------------------------------------------------------------

# Combining marks, bidi/zero-width controls, word joiners, BOM, soft hyphens:
# chars that render invisibly (or stack onto a letter) and are used to slip
# brand names past filters and human skimmers.
_HEADER_OBFUSCATION_RE = re.compile(
    "[\u0300-\u036f\u0489\u0591-\u05bd\u200b-\u200f\u202a-\u202e\u2060-\u2063\ufeff\u00ad]")

def detect_header_obfuscation(record):
    """{header_obfuscation_chars, fields} for From/Subject/Reply-To headers.

    Combining marks sprinkled over display names or subjects ("S\u034ea\u034ev...",
    "P\u03dd\u0353l\u03dd\u0353e...") survive rendering as normal-looking text
    while breaking keyword filters and brand lookups.
    """
    chars = 0
    fields = []
    for name in ("from_display", "subject"):
        n = len(_HEADER_OBFUSCATION_RE.findall(str(record.get(name) or "")))
        if n:
            chars += n
            fields.append(name)
    for value in record.get("reply_to") or []:
        if _HEADER_OBFUSCATION_RE.search(str(value or "")):
            chars += len(_HEADER_OBFUSCATION_RE.findall(str(value)))
            fields.append("reply_to")
            break
    return {"header_obfuscation_chars": chars, "fields": fields}


# Visible homoglyph tricks: math-alphanumeric / fullwidth / enclosed
# alphanumerics that render as ordinary Latin letters ("\ud835\ud5fa\ud835\ud602\ud835\ud601\ud835\ud610"
# "\ud835\ud561\ud835\ud561\ud835\ud561\ud835\ud561"), which keyword filters and human skimmers both miss.
_HOMOGLYPH_BLOCK_RE = re.compile(
    "[\U0001D400-\U0001D7FF\uFF01-\uFF5E\u2460-\u24FF]")
# Single Cyrillic/Greek characters visually identical to Latin ones; flagged
# only when adjacent to ASCII alphanumerics (mixed-script text), so pure
# Russian/Greek mail is not penalised.
_HOMOGLYPH_CHARS = "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u03ba\u03bd\u03b9\u0442\u03bf"
_MIXED_SCRIPT_RE = re.compile(
    f"[A-Za-z0-9][{_HOMOGLYPH_CHARS}]|[{_HOMOGLYPH_CHARS}][A-Za-z0-9]")


def detect_unicode_homoglyphs(record):
    """{unicode_homoglyphs_chars, fields} for headers and the raw body.

    Counts math-alphanumeric/fullwidth/enclosed lookalikes anywhere in the
    scanned fields, plus mixed-script Cyrillic/Greek pairs ("g00gle"-style
    visual spoofing at the character level).
    """
    chars = 0
    fields = []
    sources = {
        "from_display": str(record.get("from_display") or ""),
        "subject": str(record.get("subject") or ""),
        "body": str(record.get("body") or "") + str(record.get("body_html") or ""),
    }
    for name, value in sources.items():
        if not value:
            continue
        n = (len(_HOMOGLYPH_BLOCK_RE.findall(value))
             + len(_MIXED_SCRIPT_RE.findall(value)))
        if n:
            chars += n
            fields.append(name)
    for value in record.get("reply_to") or []:
        value = str(value or "")
        if _HOMOGLYPH_BLOCK_RE.search(value) or _MIXED_SCRIPT_RE.search(value):
            chars += 1
            fields.append("reply_to")
            break
    return {"unicode_homoglyphs_chars": chars, "fields": fields}


class _Sentiment:
    """Lazy DistilBERT phishing classifier on CPU + lexicon intent signals."""

    def __init__(self):
        self._pipe = None
        self._failed = False

    def _load(self):
        if self._pipe is not None or self._failed:
            return self._pipe
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            # Keep everything on CPU: the model is small and the batch is
            # tiny; GPU would only add context-switch overhead.
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            tokenizer = AutoTokenizer.from_pretrained(PHISHING_MODEL)
            model = AutoModelForSequenceClassification.from_pretrained(PHISHING_MODEL)
            model.eval()
            self._pipe = (tokenizer, model)
        except Exception as exc:
            log.warning("phishing model unavailable: %s", exc)
            self._failed = True
        return self._pipe

    def analyze(self, text, lang="", lexicon_text=None):
        """{"label", "score", "phishing", "reliable", "intent",
        "phishing_intent", "error"}.

        *lexicon_text* overrides the text the coercive lexicon scans (the
        subject-inclusive source); the model still sees *text* only.  The
        lexicon runs even when *text* is empty (image-only lures keep their
        hook in the subject), the model does not.

        The model is a 4-way classifier (legitimate/phishing email+url); the
        email and url probabilities are pooled per side so a lure that is
        really a phishing *url* still counts as phishing.
        """
        lex = lexicon_text if lexicon_text is not None else text
        intent = _lexicon_intent(lex) if lex.strip() else {
            "urgency": False,
            "threat": False,
            "reward_lure": False,
            "code_lure": False,
            "receipt_lure": False,
            "authority_impersonation": False,
            "urgency_pt": False,
            "threat_pt": False,
            "reward_lure_pt": False,
            "authority_impersonation_pt": False,
        }
        result = {
            "label": "",
            "score": 0.0,
            "phishing": False,
            # The model is English-tuned (uncased base); only trust the
            # label for English text (or when detection was unavailable).
            "reliable": lang in ("", "en", "und"),
            "intent": intent,
            "phishing_intent": _intent_is_coercive(intent),
            "error": "",
        }
        if not text or not text.strip():
            return result

        pipe = self._load()
        if pipe is None:
            result["error"] = "phishing model unavailable"
            return result
        try:
            import torch

            tokenizer, model = pipe
            inputs = tokenizer(text[:2000], return_tensors="pt",
                               truncation=True, max_length=512)
            with torch.no_grad():
                probs = torch.nn.functional.softmax(
                    model(**inputs).logits, dim=-1
                )[0].tolist()
            phishing_p = probs[1] + probs[3]
            legit_p = probs[0] + probs[2]
            result["phishing"] = phishing_p >= legit_p
            result["label"] = PHISHING_LABELS[
                max(range(len(probs)), key=probs.__getitem__)
            ]
            result["score"] = round(max(phishing_p, legit_p), 3)
        except Exception as exc:
            log.debug("phishing inference failed: %s", exc)
            result["error"] = f"phishing model: {exc}"
        return result


_SENTIMENT = _Sentiment()


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def _best_source(body_html, body):
    """The body part most likely to carry the message's content.

    multipart messages sometimes carry the real content in the plain part
    (a base64 blob mislabelled as text/plain) while the HTML part is a
    near-empty tracking shell -- and image-only lures are the exact reverse
    -- so pick whichever part is longer rather than hard-preferring HTML.
    """
    body_html = body_html or ""
    body = body or ""
    return body_html if len(body_html) >= len(body) else body


def attachment_doc_text(info):
    """Text mined from one attachment (doc text + OCR of embedded images).

    Image-only lures ship their hook inside a PDF/image attachment, so the
    body may carry no readable text at all; this text is the only place the
    lure can hide.  Glued-word OCR is re-spaced (``_space_ocr_text``) before
    the lexicon scan.  Pure: no I/O, no models.
    """
    chunks = []
    text = (info.get("doc_text") or "").strip()
    if text:
        chunks.append(text)
    for ocr in info.get("doc_image_ocr") or []:
        text = (ocr.get("text") or "").strip()
        if text:
            chunks.append(_space_ocr_text(text))
    text = ((info.get("ocr") or {}).get("text") or "").strip()
    if text:
        chunks.append(_space_ocr_text(text))
    return "\n".join(chunks)


def attachment_text(record):
    """Concatenated attachment text for every attachment on *record*."""
    return "\n".join(
        text for text in (
            attachment_doc_text(a)
            for a in record.get("attachments_analysis") or []
        ) if text
    )


def has_lure_intent(info):
    """True when one attachment's own text hits the coercive lure lexicon.

    ``phishing_intent`` scores body + subject only, so an attachment-borne
    lure is invisible to it.  score.pdf_malicious_content needs the lure
    text attributed to the document that carries it.
    """
    return _intent_is_coercive(_lexicon_intent(attachment_doc_text(info)))


# OCR lines often glue words together ("Vocepossui uma restituicao"); the
# lexicon needs word boundaries to avoid matching inside unrelated words
# ("restituic" matches "constituicao").  This heuristic re-spaces only
# letter-run boundaries that cannot be a real word (uppercase followed by
# lowercase, or a digit run next to letters), keeping real word spacing.
_OCR_GLUE_RE = re.compile(
    r"(?<=[a-záàâãéèêíìîóòôõúùûçñ])(?=[A-ZÁÀÂÃÉÈÊÍÌÎÓÒÔÕÚÙÛÇÑ])"
    r"|(?<=\d)(?=[A-Za-z])|(?<=[A-Za-z])(?=\d)"
)


def _space_ocr_text(text):
    """Heuristically re-space glued-word OCR text for lexicon scanning."""
    if not text:
        return ""
    return _OCR_GLUE_RE.sub(" ", text)


def analyze_text(body_html=None, body=None, subject="", extra_text=""):
    """Full NLP pass over one email body.

    Analyses the longer of the HTML/plain parts (structure survives
    stripping).  *subject* is prepended to the text language ID, GLiNER,
    and the coercive-lexicon scan (lures keep brand/entity hooks in the
    subject only, and image-only bodies carry no readable text).
    *extra_text* (attachment doc/OCR text) is appended to the language-ID
    and GLiNER sources and included in the coercive-lexicon scan, so
    attachment-image-only lures still fire; the sentiment model stays
    body-only.  Returns:

        {"language": str, "language_score": float,
         "entities": {"entities": [...], "error": str},
         "sentiment": {"label", "score", "reliable", "intent",
                       "phishing_intent", "error"},
         "text_length": int, "invisible_text": {...},
         "skipped_models"?: bool}

    Never raises; failures land in the sub-dict "error" fields.
    """
    source = _best_source(body_html, body)
    text = strip_html_syntax(source)
    extra_text = (extra_text or "").strip()
    # Everything scans subject + body (+ attachment text): lures keep hooks
    # like "OrderConfirmation:93345881" in the subject only, image-only
    # bodies carry no readable text at all, and attachment-image lures keep
    # their hook in OCR'd PDF/image text.  Evasion detection keeps working
    # on the body source.
    lang_source = f"{subject}\n{text}"
    if extra_text:
        lang_source = f"{lang_source}\n{extra_text}"
    lang, lang_score = _LANGID.classify(lang_source)

    invisible = detect_invisible_text(source)
    # Subject first: GLiNER entity offsets are relative to this concatenated
    # text, so the subject's characters shift every body span by len(prefix).
    prefix = f"{subject.strip()}\n" if subject.strip() else ""
    ner_text = prefix + text
    if extra_text:
        ner_text = f"{ner_text}\n{extra_text}"
    lexicon_text = ner_text

    # Garbled/junk bodies (random tokens, encrypted payloads) get no entity
    # or sentiment pass: the models would only produce noise, and GLiNER
    # chunking over 200KB of random text is pure waste.  The lexicon and
    # evasion detectors still run (they are model-free).
    if lang == "und":
        intent = _lexicon_intent(lexicon_text)
        return {
            "language": "und",
            "language_score": 0.0,
            "entities": {"entities": [], "error": ""},
            "sentiment": {
                "label": "", "score": 0.0, "reliable": False,
                "intent": intent,
                "phishing_intent": _intent_is_coercive(intent),
                "error": "",
            },
            "text_length": len(text),
            "invisible_text": invisible,
            "skipped_models": True,
        }

    entities = extract_entities(ner_text)
    sentiment = _SENTIMENT.analyze(ner_text, lang, lexicon_text=lexicon_text)

    return {
        "language": lang,
        "language_score": round(lang_score, 1),
        "entities": entities,
        "sentiment": sentiment,
        "text_length": len(text),
        "invisible_text": invisible,
    }


def analyze_record(record):
    """Enrich one parsed .eml record with NLP fields and return it.

    Adds: "nlp" = {"language", "language_score", "entities", "sentiment",
    "text_length", "invisible_text", "header_obfuscation",
    "unicode_homoglyphs", "error"}.  The model-free detectors (header
    obfuscation, unicode homoglyphs) always run; PHIH_NO_NLP=1 skips only the
    model passes.
    """
    model_free = {
        "header_obfuscation": detect_header_obfuscation(record),
        "unicode_homoglyphs": detect_unicode_homoglyphs(record),
    }
    if os.environ.get("PHIH_NO_NLP") == "1":
        record["nlp"] = {"skipped": True, **model_free}
        return record
    try:
        record["nlp"] = analyze_text(
            body_html=record.get("body_html"), body=record.get("body"),
            subject=record.get("subject"),
            extra_text=attachment_text(record),
        )
        record["nlp"].update(model_free)
    except Exception as exc:  # absolute last resort; analyze_text is guarded
        log.warning("NLP analysis failed for %s: %s", record.get("filename"), exc)
        record["nlp"] = {"error": f"nlp: {exc}", **model_free}
    return record


def warm():
    """Load GLiNER + DistilBERT once and keep them for the process lifetime.

    Batch runners pass this as a ProcessPoolExecutor initializer so each
    worker pays the model-load cost a single time at startup instead of on
    its first analyzed email.  No-op when PHIH_NO_NLP=1.
    """
    if os.environ.get("PHIH_NO_NLP") == "1":
        return
    _GLINER._load()
    _SENTIMENT._load()