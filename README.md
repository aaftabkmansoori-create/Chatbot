# 💬 Python AI Chatbot

A modern, professional ChatGPT-style chatbot powered by TF-IDF similarity matching on `faq_dataset.csv` with local Ollama fallback, two-sided conversations, and microphone voice input.

---

## 🌟 Key Features

- **🎨 Modern ChatGPT-Style Two-Sided Interface**:
  - User messages appear on the **right** side with a user avatar badge.
  - Chatbot responses appear on the **left** side with an AI avatar badge.
  - Responsive, dark-mode styling with formatted markdown and syntax-highlighted code blocks.
- **⚡ Direct & Clean Answers**: Answers questions directly without cluttering the screen with dataset debug info, source files, or confidence scores.
- **🎙️ Microphone Voice Input**: Speak your questions directly through your microphone using built-in speech recognition.
- **🤖 Ollama Local AI Fallback**: Automatically connects to your local Ollama model (`qwen3.5:4b`) if a question isn't present in the FAQ dataset.
- **📍 Minimalist Layout**: No unnecessary sidebar settings; Ollama status is displayed cleanly at the bottom.
- **💡 Quick Starter Suggestions**: Instant one-click sample queries on startup.

---

## 🚀 How to Run

### Option 1: From the Root Directory
```bash
python main.py
```

### Option 2: From the Chatbot Directory
```bash
cd chatbot
streamlit run streamlit_app.py
```
or:
```bash
python main.py
```

The app opens automatically in your browser at `http://localhost:8501` (or next available port).
