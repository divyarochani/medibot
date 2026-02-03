"""
Web-based VoiceBot Interface
Simple Flask app for browser-based voice interaction using Azure OpenAI
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import os
import tempfile
import requests
from dotenv import load_dotenv
from openai import AzureOpenAI
from elevenlabs.client import ElevenLabs
import base64
import io

load_dotenv()

app = Flask(__name__)
CORS(app)

class WebVoiceBot:
    def __init__(self):
        # Azure OpenAI Configuration
        self.azure_client = AzureOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION")
        )
        
        # Initialize ElevenLabs client
        self.elevenlabs_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
        
        self.voice_id = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
        self.medibot_url = "http://localhost:3001"

    def speech_to_text(self, audio_data):
        """Convert speech to text using Azure OpenAI Whisper"""
        try:
            # Save audio data to temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            temp_file.write(audio_data)
            temp_file.close()
            
            with open(temp_file.name, "rb") as audio_file:
                transcript = self.azure_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file
                )
            
            os.unlink(temp_file.name)
            return transcript.text
            
        except Exception as e:
            print(f"Speech-to-text error: {e}")
            return None

    def get_medical_response(self, question):
        """Get response from medibot"""
        try:
            response = requests.post(
                f"{self.medibot_url}/chat",
                json={"message": question},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                return response.json()["response"]
            else:
                return "Sorry, I'm having trouble accessing my medical knowledge."
                
        except Exception as e:
            return "Sorry, I'm having trouble connecting to my medical database."

    def text_to_speech(self, text):
        """Convert text to speech using ElevenLabs"""
        try:
            # Generate audio using the new ElevenLabs API
            audio = self.elevenlabs_client.generate(
                text=text,
                voice=self.voice_id,
                model="eleven_monolingual_v1"
            )
            
            # Collect audio chunks into bytes
            audio_bytes = b""
            for chunk in audio:
                audio_bytes += chunk
                
            return audio_bytes
            
        except Exception as e:
            print(f"Text-to-speech error: {e}")
            return None

voicebot = WebVoiceBot()

@app.route('/')
def index():
    return render_template('voicebot.html')

@app.route('/process_audio', methods=['POST'])
def process_audio():
    try:
        # Get audio data from request
        audio_data = request.files['audio'].read()
        
        # Convert speech to text
        text = voicebot.speech_to_text(audio_data)
        if not text:
            return jsonify({'error': 'Could not transcribe audio'}), 400
        
        # Get medical response
        response = voicebot.get_medical_response(text)
        
        # Convert response to speech
        audio_response = voicebot.text_to_speech(response)
        if not audio_response:
            return jsonify({'error': 'Could not generate speech'}), 400
        
        # Encode audio as base64
        audio_b64 = base64.b64encode(audio_response).decode()
        
        return jsonify({
            'transcription': text,
            'response': response,
            'audio': audio_b64
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/text_chat', methods=['POST'])
def text_chat():
    try:
        data = request.json
        question = data.get('message', '')
        
        if not question:
            return jsonify({'error': 'No message provided'}), 400
        
        # Get medical response
        response = voicebot.get_medical_response(question)
        
        # Convert response to speech
        audio_response = voicebot.text_to_speech(response)
        audio_b64 = base64.b64encode(audio_response).decode() if audio_response else None
        
        return jsonify({
            'response': response,
            'audio': audio_b64
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)