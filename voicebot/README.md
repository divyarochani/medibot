# 🎤 Medical VoiceBot - Dr. Robot

Transform your text-based medibot into a fully functional voice assistant using OpenAI Whisper and ElevenLabs!

## 🌟 Features

- **Speech-to-Text**: OpenAI Whisper for accurate transcription
- **Text-to-Speech**: ElevenLabs for natural voice responses
- **RAG Integration**: Connects to your existing medibot server
- **Web Interface**: Browser-based voice chat
- **Console Interface**: Command-line voice interaction
- **Medical Safety**: All existing medical guards and disclaimers

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd voicebot
python setup_voicebot.py
```

### 2. Configure API Keys

Edit `.env` file with your API keys:

```env
# OpenAI API Key for Whisper (Speech-to-Text)
OPENAI_API_KEY=your_openai_api_key_here

# ElevenLabs API Key for Text-to-Speech
ELEVENLABS_API_KEY=your_elevenlabs_api_key_here

# Voice Settings
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM  # Default voice (Rachel)
VOICE_STABILITY=0.5
VOICE_SIMILARITY_BOOST=0.8
```

### 3. Get API Keys

- **OpenAI**: https://platform.openai.com/api-keys
- **ElevenLabs**: https://elevenlabs.io/app/settings/api-keys

### 4. Start the Services

**Terminal 1 - Start Medibot Server:**
```bash
python medibot_server.py
```

**Terminal 2 - Start VoiceBot:**
```bash
cd voicebot

# Console version
python brain_of_doctor.py

# OR Web version
python voicebot_web.py
```

## 🎯 Usage Options

### Option 1: Console VoiceBot
- Interactive command-line interface
- Press Enter to record, Ctrl+C to stop recording
- Real-time voice conversation

### Option 2: Web VoiceBot
- Open http://localhost:5000 in your browser
- Click record button or type messages
- Modern web interface with audio playback

## 🔧 Architecture

```
User Voice Input
       ↓
   Whisper STT
       ↓
   Medibot RAG
       ↓
  ElevenLabs TTS
       ↓
   Audio Output
```

## 📁 File Structure

```
voicebot/
├── brain_of_doctor.py      # Console voice interface
├── voicebot_web.py         # Web voice interface
├── templates/
│   └── voicebot.html       # Web UI template
├── setup_voicebot.py       # Setup script
├── requirements.txt        # Dependencies
├── .env                    # API keys
└── README.md              # This file
```

## 🎛️ Voice Customization

### Change Voice
1. Browse ElevenLabs voices: https://elevenlabs.io/voices
2. Copy the voice ID
3. Update `ELEVENLABS_VOICE_ID` in `.env`

### Adjust Voice Settings
- `VOICE_STABILITY`: 0.0-1.0 (higher = more consistent)
- `VOICE_SIMILARITY_BOOST`: 0.0-1.0 (higher = more similar to original)

## 🔍 Troubleshooting

### Audio Issues
```bash
# Install audio dependencies
pip install pyaudio pygame

# On Windows, you might need:
pip install pipwin
pipwin install pyaudio
```

### Microphone Access
- Ensure browser has microphone permissions
- Check system microphone settings
- Test with other audio applications

### API Errors
- Verify API keys are correct
- Check API quotas and billing
- Ensure internet connection

## 🧪 Testing

Test individual components:

```python
# Test voice components
python brain_of_doctor.py
# Choose option 2: Test Voice Components
```

## 🔒 Security Features

All existing medibot security features are preserved:
- Medical guard (prevents diagnosis/prescriptions)
- Output filtering
- Mandatory medical disclaimers
- Input sanitization

## 📊 Performance Tips

1. **Faster Response**: Use shorter audio clips
2. **Better Quality**: Speak clearly, reduce background noise
3. **Lower Latency**: Use faster internet connection
4. **Cost Optimization**: Monitor API usage

## 🆘 Support

Common issues and solutions:

| Issue | Solution |
|-------|----------|
| No microphone access | Check browser permissions |
| Poor transcription | Speak clearly, reduce noise |
| Slow responses | Check internet connection |
| Audio playback fails | Install pygame/audio drivers |

## 🎉 Next Steps

1. **Mobile App**: Create React Native/Flutter app
2. **Real-time Streaming**: Implement WebRTC for lower latency
3. **Voice Commands**: Add wake words and commands
4. **Multi-language**: Support multiple languages
5. **Voice Cloning**: Train custom medical voice

## 📝 License

Same as parent medibot project.

---

🏥 **Medical Disclaimer**: This voice assistant provides general medical information for educational purposes only. Always consult healthcare professionals for medical advice.