"""
Structured feature extraction from SMS and email messages.

Converts raw text into structured signals:
- URL/domain analysis
- Phishing pattern detection (brand impersonation, urgency, etc.)
- Legitimate confirmation cues
- Per-message scoring
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Domain & URL extraction
# ---------------------------------------------------------------------------

_URL_RE = re.compile(
    r"https?://([^\s\"<>')\]]+)",
    re.IGNORECASE,
)

_SUSPICIOUS_DOMAIN_PATTERNS = [
    # typosquat / homoglyph
    re.compile(p, re.IGNORECASE)
    for p in [
        r"paypa1", r"paypai", r"pay-pal", r"paypal-\w+\.",
        r"amaz0n", r"amazo[n]?-\w+\.", r"amazon-\w+\.(com|net|org)",
        r"netfl[i1]x", r"netfl1x",
        r"ub3r", r"uber-\w+\.",
        r"dhl-\w+\.", r"dhl.*secure",
        r"deutscheban", r"deutsche-bank-\w+",
        r"sparkasse-\w+", r"ing-\w+",
        r"chase-\w+", r"wells-?fargo-\w+",
        r"bnp-?paribas-\w+", r"credit-?suisse-\w+",
        r"hsbc-\w+", r"barclays-\w+", r"santander-\w+",
        r"apple-?\w*\.(com|net|io)", r"appl[e3]-id",
        r"g00gle|googl3",
        r"micros0ft|m1crosoft",
        # Generic suspicious URL patterns (catch novel phishing domains)
        r"\w+-verify\.", r"\w+-secure\.", r"\w+-login\.",
        r"\w+-confirm\.", r"\w+-update\.", r"\w+-billing\.",
        # Character substitution patterns (e.g., citydriv3, r1d3share)
        r"\w*[0-9]\w*-(?:verify|secure|login|confirm)\.",
        r"r1d[e3]share", r"citydriv[e3]",
    ]
]

_KNOWN_LEGIT_DOMAINS = {
    "paypal.com", "amazon.com", "amazon.de", "netflix.com", "uber.com",
    "dhl.com", "dhl.de", "deutsche-bank.de", "sparkasse.de", "chase.com",
    "wellsfargo.com", "bnpparibas.com", "hsbc.com", "barclays.co.uk",
    "google.com", "apple.com", "microsoft.com", "ing.de",
}

# ---------------------------------------------------------------------------
# Keyword / phrase patterns
# ---------------------------------------------------------------------------

_URGENCY_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"urgent",
        r"immediately",
        r"right\s+away",
        r"verify\s+(your|now|immediately)",
        r"confirm\s+(your|now|immediately)",
        r"avoid\s+(suspension|closure|late\s+fee|return|penalty)",
        r"account\s+(lock|suspend|restrict|terminat|block|compromis)",
        r"within\s+\d+\s+hours?",
        r"immediate\s+action",
        r"service\s+(interrupt|suspend|terminat|cancel)",
        r"unauthori[sz]ed\s+(access|activity|transaction|sign|login)",
        r"security\s+alert",
        r"unusual\s+(activity|sign|login)",
        r"your\s+account\s+(has\s+been|was|is)\s+(compromis|hack|breach)",
        r"act\s+now",
    ]
]

_PAYMENT_REQUEST_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"pay\s+(the\s+)?unpaid",
        r"release\s+fee",
        r"customs?\s+fee",
        r"delivery\s+fee",
        r"shipping\s+fee",
        r"(pay|transfer|send)\s+\€?\$?\£?\d+",
        r"outstanding\s+(balance|payment|fee|amount)",
        r"overdue\s+(payment|invoice|balance)",
        r"processing\s+fee",
        r"clearance\s+fee",
        r"handling\s+fee",
        r"insurance\s+fee",
    ]
]

_VERIFY_LOGIN_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"verify\s+your\s+(identity|account|email|payment|information)",
        r"log\s*in\s+(to\s+)?(verify|confirm|update|secure)",
        r"click\s+(here|below|the\s+link)\s+to\s+(verify|confirm|update|secure)",
        r"update\s+your\s+(payment|billing|card|bank|account)",
        r"reset\s+your\s+password",
        r"secure\s+your\s+account",
    ]
]

_BRAND_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"(?:paypal|amazon|netflix|dhl|ups|fedex|uber|apple|google|microsoft|"
        r"chase|wells\s*fargo|deutsche\s*bank|sparkasse|ing|bnp|hsbc|barclays|"
        r"santander|revolut|n26|wise|transferwise)",
    ]
]

_LEGIT_CONFIRMATION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"order\s+(confirm|receipt|#|number|id)",
        r"invoice\s+(#|number|id|attached)",
        r"tracking\s+(number|#|id|code)",
        r"transaction\s+(confirm|id|#|receipt|reference)",
        r"payment\s+(confirm|received|processed|success|complete)",
        r"shipping\s+confirm",
        r"delivery\s+confirm",
        r"your\s+(purchase|order)\s+(of|for|has\s+been)",
        r"receipt\s+for\s+(your|payment|order|purchase)",
        r"statement\s+(ready|available|is\s+ready)",
    ]
]

_LOCK_THREAT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"will\s+be\s+(lock|suspend|restrict|terminat|block|delet|clos)",
        r"may\s+be\s+(lock|suspend|restrict|terminat|block|delet|clos)",
        r"has\s+been\s+(lock|suspend|restrict|block|compromis)",
        r"permanently\s+(lock|suspend|restrict|block|delet|clos)",
        r"temporary\s+(lock|restrict|hold|suspend)",
    ]
]

_AMOUNT_RE = re.compile(
    r"[\$€£]\s*[\d,]+(?:\.\d{2})?|\d[\d,]*(?:\.\d{2})?\s*(?:EUR|USD|GBP|CHF)",
    re.IGNORECASE,
)

_CITY_RE = None  # built dynamically per dataset


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class MessageFeatures:
    """Structured features extracted from a single SMS or email."""
    raw_text: str = ""
    source: str = "sms"  # sms | email
    timestamp: Optional[str] = None
    sender: str = ""
    recipient: str = ""

    # URL / domain
    urls: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    has_url: bool = False
    suspicious_domain: bool = False
    suspicious_domain_count: int = 0
    known_legit_domain: bool = False

    # Patterns
    urgency_score: float = 0.0
    urgency_phrases_count: int = 0
    verify_login: bool = False
    lock_threat: bool = False
    payment_request: bool = False
    brand_mentioned: bool = False
    brand_list: List[str] = field(default_factory=list)
    amount_mentioned: bool = False
    amount_values: List[str] = field(default_factory=list)
    legit_confirmation: bool = False

    # Composite
    phishing_score: float = 0.0
    is_phishing: bool = False
    is_legit_confirmation: bool = False

    # Linking
    biotag: Optional[str] = None
    matched_user: Optional[str] = None


def extract_message_features(
    text: str,
    source: str = "sms",
    known_cities: Optional[set] = None,
) -> MessageFeatures:
    """Extract structured features from a raw SMS or email text."""
    mf = MessageFeatures(raw_text=text, source=source)

    # --- Parse header ---
    if source == "sms":
        m = re.search(r"From:\s*(.+)", text)
        if m:
            mf.sender = m.group(1).strip()
        m = re.search(r"To:\s*(.+)", text)
        if m:
            mf.recipient = m.group(1).strip()
        m = re.search(r"Date:\s*(.+)", text)
        if m:
            mf.timestamp = m.group(1).strip()
    elif source == "email":
        m = re.search(r"From:\s*(.+)", text)
        if m:
            mf.sender = m.group(1).strip()
        m = re.search(r"Subject:\s*(.+)", text)
        if m:
            mf.recipient = m.group(1).strip()  # store subject in recipient for emails
        m = re.search(r"Date:\s*(.+)", text)
        if m:
            mf.timestamp = m.group(1).strip()

    # --- URLs & domains ---
    urls = _URL_RE.findall(text)
    mf.urls = urls
    mf.domains = list({_extract_root_domain(u) for u in urls})
    mf.has_url = len(urls) > 0

    suspicious_count = 0
    for domain in mf.domains:
        for pat in _SUSPICIOUS_DOMAIN_PATTERNS:
            if pat.search(domain):
                suspicious_count += 1
                break
        if domain.lower() in _KNOWN_LEGIT_DOMAINS:
            mf.known_legit_domain = True

    mf.suspicious_domain = suspicious_count > 0
    mf.suspicious_domain_count = suspicious_count

    # --- Urgency ---
    urgency_hits = sum(1 for p in _URGENCY_PATTERNS if p.search(text))
    mf.urgency_phrases_count = urgency_hits
    mf.urgency_score = min(1.0, urgency_hits * 0.12)

    # --- Verify / login ---
    mf.verify_login = any(p.search(text) for p in _VERIFY_LOGIN_PATTERNS)

    # --- Lock threat ---
    mf.lock_threat = any(p.search(text) for p in _LOCK_THREAT_PATTERNS)

    # --- Payment request ---
    mf.payment_request = any(p.search(text) for p in _PAYMENT_REQUEST_PATTERNS)

    # --- Brand ---
    brands = set()
    for p in _BRAND_PATTERNS:
        for m in p.finditer(text):
            brands.add(m.group(0).lower())
    mf.brand_mentioned = len(brands) > 0
    mf.brand_list = sorted(brands)

    # --- Amount mention ---
    amount_matches = _AMOUNT_RE.findall(text)
    mf.amount_mentioned = len(amount_matches) > 0
    mf.amount_values = amount_matches[:5]

    # --- Legitimate confirmation ---
    mf.legit_confirmation = any(p.search(text) for p in _LEGIT_CONFIRMATION_PATTERNS)

    # --- Composite phishing score ---
    score = 0.0
    if mf.suspicious_domain:
        score += 0.40 * mf.suspicious_domain_count
    score += mf.urgency_score * 0.3
    if mf.verify_login:
        score += 0.15
    if mf.lock_threat:
        score += 0.15
    if mf.payment_request:
        score += 0.12
    if mf.brand_mentioned and mf.suspicious_domain:
        score += 0.10  # brand impersonation

    mf.phishing_score = min(1.0, score)
    mf.is_phishing = mf.phishing_score >= 0.35
    mf.is_legit_confirmation = mf.legit_confirmation and not mf.is_phishing

    return mf


def _extract_root_domain(url: str) -> str:
    """Get root domain from URL string."""
    # Remove path
    domain = url.split("/")[0]
    # Remove port
    domain = domain.split(":")[0]
    return domain.lower()


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def extract_all_message_features(
    sms_list: list,
    mail_list: list,
) -> List[MessageFeatures]:
    """Process all SMS and emails into structured features."""
    results = []

    for item in sms_list:
        text = item.get("sms", "") if isinstance(item, dict) else str(item)
        mf = extract_message_features(text, source="sms")
        results.append(mf)

    for item in mail_list:
        text = item.get("mail", "") if isinstance(item, dict) else str(item)
        mf = extract_message_features(text, source="email")
        results.append(mf)

    return results
