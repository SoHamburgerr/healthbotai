# HealthBot AI — Healthcare Domain Chatbot

An intelligent, domain-specific **Healthcare Virtual Assistant** built with **Python**, **Streamlit**, and the **Google Gemini API** (`google-genai`).

## Features

1. **Healthcare Domain Specialization**: Guided by clinical safety system instructions (general health education, symptom awareness, first aid, nutrition, red-flag emergency escalation, and non-diagnostic disclaimers).
2. **Voice-Based Interaction**: Built-in microphone recording via `st.audio_input` sent natively to Gemini's multimodal audio endpoint.
3. **Multilingual Support**: Supports English, Hindi (हिन्दी), Kannada (ಕನ್ನಡ), Tamil (தமிழ்), Telugu (తెలుగు), Spanish (Español), French (Français), and Auto-detect.
4. **Persistent Chat History**: Automatically saves conversations locally as JSON under `chat_history/` so previous consultations can be reloaded from the sidebar.
5. **Clear Conversation**: Reset or delete the active conversation at any time.
6. **Download Conversation**: Export full consultation transcripts in `.txt`, `.md`, or `.json` formats.

## Project Structure

```text
healthbotai/
├── app.py                        # Streamlit web UI & session orchestration
├── healthcare_bot/
│   ├── __init__.py
│   ├── config.py                 # Healthcare system prompts, languages, models, quick prompts
│   ├── gemini_client.py          # Google Gemini API client wrapper (text + voice audio)
│   └── history_store.py          # JSON persistence & .txt/.md/.json transcript exporters
├── tests/
│   └── test_chatbot.py           # Pytest unit tests
├── .vscode/
│   ├── extensions.json           # Recommended VS Code extensions
│   ├── launch.json               # F5 debug/run profile for Streamlit
│   └── settings.json             # Python interpreter & Ruff formatting settings
├── PROJECT_REPORT.md             # Assignment project report (BCS515B)
├── requirements.txt              # Python dependencies
├── .env.example                  # Sample environment file for GEMINI_API_KEY
└── .gitignore
```

## Setup & Running in VS Code

1. **Open the folder** `healthbotai` in VS Code.
2. **Activate the virtual environment** (already created in `.venv`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies** (if setting up from the zip on another machine):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. **Configure your Gemini API Key**:
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_actual_key`, **or**
   - Paste your Gemini API key directly into the sidebar input box when the app opens.
5. **Run the Streamlit app**:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Or press **F5** in VS Code using the preconfigured `Run HealthBot AI (Streamlit)` launch profile.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
