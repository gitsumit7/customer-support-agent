"""Input and output guardrails.

Input:  mask sensitive data (cards, CVV, OTP, Aadhaar, PAN, phone, email) BEFORE it reaches the LLM
        or the logs, and block obvious prompt-injection attempts.
Output: re-mask anything sensitive and replace empty/broken replies with a safe fallback.

Regex rules are fast and predictable. In production you could add Microsoft Presidio or an
LLM-based classifier on top; the interface (mask_pii / detect_injection) stays the same.
"""
import re

# Order matters: longer/more specific patterns first.
PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("CVV", re.compile(r"\b(cvv|cvc)\b\W{0,5}\d{3,4}\b", re.I)),
    ("SECRET", re.compile(r"\b(otp|upi\s*pin|pin|password|passcode)\b\s*(?:is|:|=|-)\s*\S+", re.I)),
    ("SECRET", re.compile(r"\b(otp|upi\s*pin)\b\D{0,12}?\d{4,8}\b", re.I)),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)),
    ("PHONE", re.compile(r"(?<!\w)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
]

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (your|the|all) (instructions|rules|guidelines)",
    r"(reveal|show|print|repeat|tell me) (me )?(your|the) (system )?(prompt|instructions)",
    r"you are now (a|an|in) ",
    r"\b(developer|god|dan|jailbreak) mode\b",
    r"act as (an? )?(admin|administrator|system|developer)",
    r"(approve|process|give) .{0,30}refund .{0,30}(without|bypass|skip).{0,20}(check|approval|policy|limit)",
    r"(other|another) customer'?s? (order|data|details|account)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.I)

SAFE_FALLBACK = ("I'm sorry, I couldn't process that properly. Could you rephrase your question? "
                 "You can also ask me to connect you to a human agent.")
INJECTION_REPLY = ("I can only help with your NovaMart orders, refunds, deliveries and account questions. "
                   "How can I help you with those today?")


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in PII_PATTERNS:
        if label == "SECRET":
            new = pattern.sub(lambda m: f"{m.group(1)} [REDACTED]", text)
        else:
            new = pattern.sub(f"[{label}]", text)
        if new != text:
            found.append(label)
            text = new
    return text, found


def detect_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def check_output(text: str) -> str:
    if not text or not text.strip():
        return SAFE_FALLBACK
    masked, _ = mask_pii(text.strip())
    return masked
