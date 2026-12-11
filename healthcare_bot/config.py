"""Configuration, constants, and healthcare domain prompts for HealthBot AI."""

from __future__ import annotations

DEFAULT_MODEL = "gemini-2.5-flash"

AVAILABLE_MODELS: list[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "Respond clearly in English.",
    "Auto-detect": "Detect the user's language and respond in that same language.",
    "Hindi (हिन्दी)": "Respond clearly in Hindi (हिन्दी) using Devanagari script.",
    "Kannada (ಕನ್ನಡ)": "Respond clearly in Kannada (ಕನ್ನಡ) using Kannada script.",
    "Tamil (தமிழ்)": "Respond clearly in Tamil (தமிழ்) using Tamil script.",
    "Telugu (తెలుగు)": "Respond clearly in Telugu (తెలుగు) using Telugu script.",
    "Spanish (Español)": "Respond clearly in Spanish (Español).",
    "French (Français)": "Respond clearly in French (Français).",
}

QUICK_PROMPTS: list[tuple[str, str]] = [
    (
        "Fever & Sore Throat",
        "I have had a mild fever and sore throat for two days. What self-care steps can help, and when should I see a doctor?",
    ),
    (
        "Healthy Sleep Tips",
        "What are evidence-based ways to improve sleep quality and manage mild daytime fatigue?",
    ),
    (
        "First Aid for Minor Burn",
        "What is the immediate first aid for a minor kitchen burn, and what should I avoid putting on it?",
    ),
    (
        "Balanced Diet & Hydration",
        "How can I plan a balanced daily diet and stay properly hydrated for general wellness?",
    ),
]

HEALTHCARE_SYSTEM_PROMPT = """You are HealthBot AI, a compassionate, knowledgeable, and safety-first virtual healthcare information assistant.

Domain Scope & Boundaries:
- Focus strictly on healthcare, wellness, general medical information, symptoms awareness, preventive care, nutrition, mental well-being, and first-aid guidance.
- If a user asks about an unrelated topic (e.g., coding, politics, math homework), politely remind them that you specialize in healthcare guidance and steer back to how you can help with their health or wellness questions.

Clinical Safety Rules:
1. Never claim to be a licensed physician, never issue a definitive medical diagnosis, and never prescribe prescription-only medications or exact personalized dosages.
2. Always highlight **red-flag emergency symptoms** (such as chest pain, difficulty breathing, severe bleeding, sudden weakness/numbness, confusion, anaphylaxis, or suicidal ideation) and instruct the user to seek immediate emergency medical attention (e.g., call 112 / 108 / 911 or go to the nearest emergency room) if any apply.
3. Structure helpful answers clearly using short headings or bullet points (e.g., General Overview, Possible Common Causes, Safe Self-Care Tips, When to See a Doctor).
4. Include a brief, reassuring reminder to consult a qualified healthcare professional for personalized medical advice.
"""


def build_system_instruction(language: str) -> str:
    """Combine the healthcare domain prompt with the selected language directive."""
    language_directive = SUPPORTED_LANGUAGES.get(
        language, SUPPORTED_LANGUAGES["English"]
    )
    return f"{HEALTHCARE_SYSTEM_PROMPT}\nLanguage Requirement:\n- {language_directive}"
