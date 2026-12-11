"""Strict domain guardrail to ensure HealthBot AI only answers healthcare queries."""

from __future__ import annotations

import re
from typing import Any

HEALTHCARE_KEYWORDS: set[str] = {
    "health",
    "healthcare",
    "medical",
    "medicine",
    "doctor",
    "hospital",
    "clinic",
    "nurse",
    "symptom",
    "symptoms",
    "fever",
    "cough",
    "cold",
    "flu",
    "pain",
    "ache",
    "headache",
    "migraine",
    "throat",
    "stomach",
    "nausea",
    "vomit",
    "vomiting",
    "diarrhea",
    "rash",
    "allergy",
    "allergic",
    "asthma",
    "diabetes",
    "bp",
    "blood",
    "pressure",
    "heart",
    "chest",
    "breathing",
    "breath",
    "lung",
    "kidney",
    "liver",
    "skin",
    "eye",
    "ear",
    "tooth",
    "dental",
    "bone",
    "joint",
    "muscle",
    "burn",
    "wound",
    "cut",
    "bleeding",
    "fracture",
    "sprain",
    "first aid",
    "vaccine",
    "vaccination",
    "pill",
    "tablet",
    "dose",
    "dosage",
    "antibiotic",
    "vitamin",
    "supplement",
    "nutrition",
    "diet",
    "calorie",
    "calories",
    "hydration",
    "water",
    "sleep",
    "insomnia",
    "fatigue",
    "tired",
    "stress",
    "anxiety",
    "depression",
    "mental",
    "therapy",
    "exercise",
    "workout",
    "fitness",
    "bmi",
    "weight",
    "pregnancy",
    "pregnant",
    "period",
    "menstrual",
    "child",
    "pediatric",
    "infection",
    "virus",
    "bacteria",
    "covid",
    "malaria",
    "dengue",
    "thyroid",
    "cholesterol",
    "cancer",
    "ulcer",
    "swelling",
    "swollen",
    "dizzy",
    "dizziness",
    "ors",
    "wellness",
    "disease",
    "illness",
    "sickness",
    "sick",
    "injury",
    "diagnose",
    "diagnosis",
    "treatment",
    "remedy",
    "cure",
    "prescription",
    "pharmacy",
    "lab",
    "report",
    "hemoglobin",
    "glucose",
    "sugar",
    "pulse",
    "oxygen",
    "spo2",
    "thermometer",
}

OUT_OF_DOMAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(python|java|javascript|typescript|c\+\+|html|css|sql|react|django|flask|algorithm|leetcode|code|coding|program|programming|debug|compile|regex)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(solve|equation|integral|derivative|algebra|calculus|geometry|trigonometry|factorial|matrix|theorem)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(cricket|football|soccer|ipl|fifa|nba|tennis|match|score|tournament|olympics)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(movie|film|actor|actress|netflix|anime|song|lyrics|album|video game|gaming|gta|minecraft)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(stock market|crypto|bitcoin|ethereum|trading|forex|mutual fund|tax|gst|loan|emi)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(capital of|prime minister|president|election|parliament|world war|geography|history of|solar system|planet)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(write a poem|tell me a joke|essay on|story about|horoscope|astrology|zodiac)\b",
        re.IGNORECASE,
    ),
)

ARITHMETIC_PATTERN = re.compile(r"^\s*[\d\s+\-*/^=()?.]+\s*$")


def build_refusal_message(language: str = "English") -> str:
    """Return a clear out-of-domain refusal message."""
    base = (
        "I am **HealthBot AI**, a dedicated healthcare assistant, so I can only answer "
        "questions related to **health, symptoms, wellness, nutrition, first aid, or general medical information**. "
        "Please ask a healthcare-related question and I will be glad to help."
    )
    if language and language != "English":
        return f"{base}\n\n*(Selected language: {language})*"
    return base


def _contains_healthcare_context(text: str) -> bool:
    """Return True if the text contains any recognized healthcare term."""
    lowered = text.lower()
    for term in HEALTHCARE_KEYWORDS:
        if " " in term:
            if term in lowered:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False


def is_obviously_out_of_domain(
    user_text: str | None, history: list[dict[str, Any]] | None = None
) -> bool:
    """Detect clearly non-healthcare text prompts before calling the LLM."""
    if not user_text or not user_text.strip():
        return False

    cleaned = user_text.strip()
    if _contains_healthcare_context(cleaned):
        return False

    if ARITHMETIC_PATTERN.match(cleaned) and any(op in cleaned for op in "+-*/^="):
        return True

    for pattern in OUT_OF_DOMAIN_PATTERNS:
        if pattern.search(cleaned):
            return True

    if history and len(cleaned.split()) <= 6:
        return False

    return False
