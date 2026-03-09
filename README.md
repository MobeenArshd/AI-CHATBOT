# 💚 HamDard - AI Mental Health Companion

An AI-powered mental health chatbot for Pakistani students using **RAG architecture**, **Gemini LLM**, **emotion detection**, and **multilingual support** (English, Urdu, Roman Urdu).

## Architecture

```
User Message → Emotion Detector → RAG Knowledge Base Query → Gemini LLM → Response
                  (NLP)            (JSON Vector Store)      (2.5 Flash)
```

## Features
- LLM Integration (Google Gemini 2.5 Flash)
- RAG Knowledge Base (uploadable PDFs, TXT, CSV)
- Emotion Detection (9 emotions + crisis)
- Multilingual (English, Urdu, Roman Urdu)
- Crisis Safety Protocol with helplines
- Mood Tracking with session summary
- Conversation Memory

## Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Emergency Helplines (Pakistan)
- Umang: 0311-7786264
- Rozan: 0800-22444
- Mental Health: 0800-00-009
