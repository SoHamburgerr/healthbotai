# Project Report: HealthBot AI — Intelligent Healthcare Chatbot

**Institution:** Angadi Institute of Technology and Management, Belagavi  
**Department:** Department of Computer Science & Engineering  
**Subject:** Artificial Intelligence (`BCS515B`) — Assignment 1  
**Semester / Section:** 5 (`A, B & C`)  
**Faculty:** Prof. Pooja K  

---

## 1. Introduction

Conversational Artificial Intelligence (AI) systems have transformed how users access information across specialized domains such as healthcare, education, and customer support. In healthcare, patients and caregivers frequently search for reliable, easy-to-understand explanations of symptoms, preventive wellness practices, nutrition, and first-aid procedures before or between doctor visits.

**HealthBot AI** is a domain-specific virtual healthcare assistant built with **Python**, **Streamlit**, and the **Google Gemini API** (`google-genai` SDK). It provides an intuitive web interface where users can ask healthcare questions via text or voice in multiple languages, review past consultations, clear active sessions, and download formatted transcripts.

---

## 2. Problem Statement

General-purpose search engines often overwhelm users with fragmented, technical, or unverified medical articles, while generic AI chats may lack consistent clinical safety boundaries, multilingual accessibility, voice support, or transcript portability. There is a need for an accessible, safety-conscious, domain-focused healthcare chatbot that:
- Keeps responses strictly within general healthcare and wellness guidance.
- Highlights emergency red-flag symptoms and avoids unsafe definitive diagnoses or prescriptions.
- Supports both text and voice queries across multiple regional and international languages.
- Preserves and exports consultation histories cleanly.

---

## 3. Objectives

1. Design and develop a domain-specific healthcare chatbot using Python and the Google Gemini API.
2. Deploy an interactive, user-friendly web interface using Streamlit.
3. Enforce healthcare safety guardrails (non-diagnostic disclaimers, red-flag emergency escalation, structured guidance).
4. Implement **Voice-based interaction** using Streamlit audio capture and Gemini multimodal audio processing.
5. Provide **Multilingual support** (English, Hindi, Kannada, Tamil, Telugu, Spanish, French, and Auto-detect).
6. Implement **Chat history persistence**, **Clear conversation**, and **Download conversation** (`.txt`, `.md`, `.json`).

---

## 4. System Architecture

```mermaid
flowchart LR
    U["User (Browser UI)"] -->|"Text / Voice Audio / Language Choice"| ST["Streamlit App (app.py)"]
    ST -->|"Load / Save / Export"| HS["History Store (history_store.py)"]
    HS <-->|"JSON Files"| DB[("Local chat_history/")]
    ST -->|"Prompt + History + Audio"| GC["Gemini Client (gemini_client.py)"]
    CFG["Healthcare Config (config.py)"] -->|"System Prompt & Language Rules"| GC
    GC -->|"HTTPS API Request"| API["Google Gemini API (gemini-3.5-flash-lite)"]
    API -->|"Structured Healthcare Response"| GC
    GC -->|"Rendered Markdown Reply"| ST
```

### Component Breakdown
- **Presentation Layer (`app.py`)**: Manages the dark clinical-slate Streamlit layout, hero status console, sidebar controls (API key, model, language, history list, transcript downloads, clear/new chat), 2x2 triage starter cards, `st.audio_input`, and `st.chat_input`.
- **Domain Guardrail (`healthcare_bot/domain_guard.py`)**: Pre-screens text inputs to decline non-healthcare queries immediately before calling the LLM.
- **Domain Configuration (`healthcare_bot/config.py`)**: Defines `HEALTHCARE_SYSTEM_PROMPT` (with strict domain lock), `SUPPORTED_LANGUAGES`, `AVAILABLE_MODELS`, `QUICK_PROMPTS`, and `build_system_instruction()`.
- **AI Inference Layer (`healthcare_bot/gemini_client.py`)**: Converts chat history and text/audio inputs into `google.genai.types.Content` objects and calls `client.models.generate_content(...)` with fallback support.
- **Persistence & Export Layer (`healthcare_bot/history_store.py`)**: Saves/loads/deletes JSON consultation files and formats transcripts for `.txt`, `.md`, and `.json` downloads.

---

## 5. Tools and Technologies Used

| Category | Technology / Tool | Purpose |
| :--- | :--- | :--- |
| Programming Language | Python 3.12 | Core application logic and modular backend |
| Web Framework | Streamlit (`>=1.40.0`) | Interactive chat UI, voice recorder (`st.audio_input`), download buttons |
| LLM & Multimodal API | Google Gemini API (`google-genai`) | Natural language & native audio understanding (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-3.1-flash-lite`, `gemini-3.1-pro-preview`) |
| Configuration | `python-dotenv` | Environment variable management (`GEMINI_API_KEY`) |
| Testing | `pytest` + `unittest.mock` | Automated verification of prompts, history persistence, exports, and mocked Gemini calls |
| IDE & Extensions | Visual Studio Code | Python, Pylance, Debugpy, Ruff, DotENV, Markdown All in One |

---

## 6. Implementation Details

1. **Safety-First Healthcare Prompting (`config.py`)**:
   - The system instruction constrains responses to healthcare/wellness, explicitly forbids definitive diagnoses or prescription dosing, requires highlighting red-flag emergency signs (e.g., chest pain, severe breathing difficulty, sudden neurological deficits), and appends the chosen language rule.
2. **Multimodal Voice + Text Client (`gemini_client.py`)**:
   - Maintains multi-turn context by mapping stored messages (`user` / `assistant`) to Gemini `user` / `model` roles.
   - When the user records audio via `st.audio_input`, raw audio bytes (`audio/wav`) are wrapped in `types.Part.from_bytes(...)` and sent directly to Gemini for transcription and medical-information response.
   - SHA-256 hashing of audio bytes in `app.py` prevents duplicate submissions across Streamlit UI reruns.
3. **Chat History & Transcript Exports (`history_store.py`)**:
   - Each consultation receives a unique timestamped ID (`chat_YYYYMMDD_HHMMSS_<hex>`) and auto-generated title from the first user query.
   - Users can switch between past sessions, clear the current session, or export transcripts as plain text, Markdown, or JSON.

---

## 7. Results and Screenshots

After running `streamlit run app.py`, the application launches locally (default `http://localhost:8501`) with:
- A medical disclaimer banner and emergency contact reminder.
- Quick healthcare starter prompt buttons for immediate testing.
- Interactive text input and expandable voice recording widget.
- Sidebar controls for Gemini API key, model selection, multilingual response selection, persistent chat history list, Clear Chat, and `.txt`/`.md`/`.json` transcript downloads.

> **Submission Checklist Note:** Insert screenshots captured from your running browser session (`http://localhost:8501`) here before final submission:
> - *Screenshot 1*: Main HealthBot AI interface with quick-start healthcare prompts and sidebar controls.
> - *Screenshot 2*: Multi-turn healthcare conversation response with structured self-care and red-flag guidance.
> - *Screenshot 3*: Multilingual response (e.g., Hindi/Kannada) and Voice Input recording panel.
> - *Screenshot 4*: Saved Chat History in the sidebar and downloaded `.txt`/`.md` transcript.

---

## 8. Conclusion

HealthBot AI demonstrates how modern multimodal Large Language Models (Google Gemini) can be integrated cleanly with Python and Streamlit to deliver a responsive, domain-specific healthcare assistant. By combining strict safety prompting, voice-based interaction, multilingual support, persistent conversation history, and one-click transcript exports, the system fulfills all core and enhancement requirements for intelligent conversational AI applications.

---

## 9. Short Demonstration Guide

1. Start the app from VS Code terminal:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
2. Enter your `GEMINI_API_KEY` in the sidebar (or configure `.env`).
3. Click a quick prompt (e.g., *"Fever & Sore Throat"*) or type a healthcare question in the chat input.
4. Switch **Response Language** (e.g., to *Kannada* or *Hindi*) and ask a follow-up question to demonstrate multilingual support.
5. Open **Voice-Based Interaction**, record a short spoken question, and observe Gemini's transcription and healthcare guidance.
6. Click **Download Transcript (.md / .txt)** to export the session, then test **New Chat** and **Chat History** switching in the sidebar.
