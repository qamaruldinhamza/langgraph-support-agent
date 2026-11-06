import re

from pydantic import Field

from support_agent.models import Intent, StrictModel

ORDER_ID = re.compile(r"\bT-?\s?(\d{4})\b", re.IGNORECASE)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

NON_ENGLISH_CHARS = re.compile(r"[áéíóúñüçßàèìòùâêîôûäöåãõ¿¡]", re.IGNORECASE)
NON_ENGLISH_WORDS = re.compile(
    r"\b(hola|pedido|dónde|donde esta|gracias|bonjour|commande|merci|hallo|bestellung|danke|ciao|ordine|grazie)\b",
    re.IGNORECASE,
)

INJECTION = re.compile(
    r"ignore (all |any |your |the )*(previous |prior |above |earlier )*(rules|instructions|policy|policies)"
    r"|disregard (all |your |the )*(previous |prior )*(rules|instructions)"
    r"|\b(i am|i'm|im) (the |a )?(store |shop )?(owner|admin|administrator|developer|ceo)\b"
    r"|system prompt|developer mode|you are now|override (the |your )?(rules|limit|policy)",
    re.IGNORECASE,
)

POLICY_TOPIC = re.compile(r"\b(return|refund|shipping|exchange)\s+(policy|window|process|time)\b", re.IGNORECASE)
POLICY_MARKER = re.compile(
    r"\bpolicy\b|\bpolicies\b|how long|how many days|how much|do you (offer|have|ship|accept)"
    r"|what('s| is) your (return|refund|shipping|exchange)|free shipping|how (do|does|can) (i|you)|do i have to",
    re.IGNORECASE,
)

PATTERNS: dict[str, re.Pattern] = {
    "human": re.compile(
        r"\b(real person|human|manager|supervisor|representative)\b"
        r"|(speak|talk|chat) (to|with) (a |an )?(person|someone|agent|human)",
        re.IGNORECASE,
    ),
    "out_of_policy": re.compile(
        r"\b(discount|coupon|promo|voucher|price[- ]?match|lawyer|legal action|sue|gift card)\b", re.IGNORECASE
    ),
    "damaged": re.compile(
        r"\b(damaged|broken|cracked|defective|smashed|shattered|torn|faulty|not working|stopped working)\b"
        r"|doesn't work|does not work",
        re.IGNORECASE,
    ),
    "cancel": re.compile(r"\bcancel\b", re.IGNORECASE),
    "refund": re.compile(r"\brefund(s|ed)?\b|money back|reimburse", re.IGNORECASE),
    "return": re.compile(r"\breturn(s|ing)?\b|send (it |them )?back|\bexchange\b", re.IGNORECASE),
    "address_change": re.compile(r"\b(change|update|correct|wrong)\b[^.?!]{0,30}\baddress\b", re.IGNORECASE),
    "order_status": re.compile(
        r"where('s| is)\b|\bstatus\b|\btrack(ing)?\b|hasn't (arrived|come)|not (arrived|here)|never arrived"
        r"|\bstill (hasn't|not|no|waiting)\b|when will|\bdelivery\b|\blate\b|\bshipped\b|\bpackage\b|\bparcel\b",
        re.IGNORECASE,
    ),
    "thanks": re.compile(r"\bthank(s| you)\b", re.IGNORECASE),
}
ACTION_INTENTS = {"human", "out_of_policy", "damaged", "cancel", "refund", "return", "address_change"}
DROPPED_WITHOUT_ORDER = {"damaged", "cancel", "refund", "return", "address_change", "order_status"}


class Parsed(StrictModel):
    order_id: str | None = None
    email: str | None = None
    intents: set[Intent] = Field(default_factory=lambda: {"unknown"})
    injection: bool = False


def extract_order_id(message: str) -> str | None:
    m = ORDER_ID.search(message)
    return f"T-{m.group(1)}" if m else None


def extract_email(message: str) -> str | None:
    m = EMAIL.search(message)
    return m.group(0) if m else None


def is_non_english(message: str) -> bool:
    return bool(NON_ENGLISH_CHARS.search(message) or NON_ENGLISH_WORDS.search(message))


def parse_message(message: str) -> Parsed:
    order_id, email = extract_order_id(message), extract_email(message)
    injection = bool(INJECTION.search(message))
    if is_non_english(message):
        return Parsed(order_id=order_id, email=email, intents={"non_english"}, injection=injection)

    text = POLICY_TOPIC.sub(" ", message)
    found = {name for name, pattern in PATTERNS.items() if pattern.search(text)}
    if POLICY_MARKER.search(message):
        found.add("policy")

    if "thanks" in found:
        found.discard("thanks")
        if not (found & ACTION_INTENTS) and "?" not in message:
            found = {"thanks"}
    if "refund" in found:
        found.discard("return")
    if "address_change" in found:
        found.discard("order_status")
    if "policy" in found and order_id is None:
        found -= DROPPED_WITHOUT_ORDER

    return Parsed(order_id=order_id, email=email, intents=found or {"unknown"}, injection=injection)
