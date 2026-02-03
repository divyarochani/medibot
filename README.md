# MediBot 🩺🎤

An AI-powered medical chatbot with voice interaction capabilities using Azure OpenAI and ElevenLabs.

## Features

- 🤖 **Medical Q&A**: RAG-based medical information using vector database
- 🎤 **Voice Input**: Real-time speech-to-text (like WhatsApp)
- 🔊 **Voice Output**: Text-to-speech responses
- 🎤➡️🔊 **Speech-to-Speech**: Direct voice conversations
- 🛡️ **Safety Guards**: Medical and content filtering
- 📱 **Modern UI**: React frontend with Tailwind CSS
- ⚡ **Streaming**: Real-time response streaming

## Tech Stack

- **Backend**: FastAPI, LangChain, Azure OpenAI, ElevenLabs
- **Frontend**: React, Vite, Tailwind CSS
- **Vector DB**: FAISS with medical documents
- **Voice**: ElevenLabs STT/TTS

## Setup

### 1. Clone Repository
```bash
git clone https://github.com/divyarochani/medibot.git
cd medibot
```

### 2. Environment Variables
Copy the template files and add your API keys:

```bash
cp .env.template .env
cp voicebot/.env.template voicebot/.env
```

Edit `.env` with your credentials:
```env
AZURE_OPENAI_ENDPOINT="your_azure_openai_endpoint"
AZURE_OPENAI_API_KEY="your_azure_openai_api_key"
AZURE_OPENAI_DEPLOYMENT_NAME="your_deployment_name"
AZURE_OPENAI_API_VERSION="2025-01-01-preview"

ELEVENLABS_API_KEY="your_elevenlabs_api_key"
ELEVENLABS_VOICE_ID="21m00Tcm4TlvDq8ikWAM"
```

### 3. Install Dependencies

**Backend:**
```bash
pip install fastapi uvicorn langchain langchain-openai langchain-community faiss-cpu elevenlabs python-dotenv python-multipart
```

**Frontend:**
```bash
cd frontend
npm install
```

### 4. Create Vector Database
```bash
python craete_memory_for_llm.py
```

### 5. Run Application

**Start Backend (Terminal 1):**
```bash
python medibot_server_clean.py
```

**Start Frontend (Terminal 2):**
```bash
cd frontend
npm run dev
```

## Usage

1. **Text Chat**: Type medical questions and get streaming responses
2. **Voice-to-Text**: Click "🎤 Voice to Text" to transcribe speech to input box
3. **Voice Chat**: Click "🎤➡️🔊 Voice Chat" for full voice conversation
4. **Speak Response**: Click "🔊 Speak Last Response" to hear bot responses

## API Endpoints

- `POST /chat` - Text chat
- `POST /chat/stream` - Streaming text chat
- `POST /chat/speech-to-speech` - Voice conversation
- `POST /tts` - Text-to-speech
- `GET /health` - Health check

## Security Features

- Medical-specific content filtering
- Harmful content detection
- Mandatory medical disclaimers
- Azure OpenAI content filtering

## File Structure

```
medibot/
├── medibot_server_clean.py    # Main FastAPI server
├── craete_memory_for_llm.py   # Vector DB creation
├── frontend/                  # React frontend
├── data/                      # Medical PDF documents
├── vectorstore/               # FAISS vector database
└── voicebot/                  # Legacy voice components
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## License

MIT License - see LICENSE file for details.