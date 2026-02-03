"""
VoiceBot - Medical Voice Assistant
Integrates speech-to-text (Azure OpenAI Whisper) and text-to-speech (ElevenLabs) with existing RAG medibot
"""

import os
import asyncio
import tempfile
import requests
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import AzureOpenAI
from elevenlabs.client import ElevenLabs
import pyaudio
import wave
import threading
import time

# Load environment variables
load_dotenv()

class MedicalVoiceBot:
    def __init__(self):
        # Azure OpenAI Configuration
        self.azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        self.elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY")
        
        # Voice settings
        self.voice_id = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
        self.voice_stability = float(os.getenv("VOICE_STABILITY", "0.5"))
        self.voice_similarity_boost = float(os.getenv("VOICE_SIMILARITY_BOOST", "0.8"))
        
        # Initialize Azure OpenAI client
        self.azure_client = AzureOpenAI(
            azure_endpoint=self.azure_endpoint,
            api_key=self.azure_api_key,
            api_version=self.azure_api_version
        )
        
        # Initialize ElevenLabs client
        self.elevenlabs_client = ElevenLabs(api_key=self.elevenlabs_api_key)
        
        # Audio settings
        self.chunk = 1024
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 44100
        self.record_seconds = 10  # Max recording time
        
        # Medibot server URL
        self.medibot_url = "http://localhost:3001"
        
        print("🎤 Medical VoiceBot initialized!")
        print("🔊 Voice ID:", self.voice_id)
        print("🏥 Medibot server:", self.medibot_url)
        print("☁️ Using Azure OpenAI for speech recognition")

    def record_audio(self):
        """Record audio from microphone"""
        print("🎤 Recording... (Press Ctrl+C to stop)")
        
        audio = pyaudio.PyAudio()
        
        stream = audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk
        )
        
        frames = []
        
        try:
            while True:
                data = stream.read(self.chunk)
                frames.append(data)
        except KeyboardInterrupt:
            print("🛑 Recording stopped")
        
        stream.stop_stream()
        stream.close()
        audio.terminate()
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        
        wf = wave.open(temp_file.name, 'wb')
        wf.setnchannels(self.channels)
        wf.setsampwidth(audio.get_sample_size(self.format))
        wf.setframerate(self.rate)
        wf.writeframes(b''.join(frames))
        wf.close()
        
        return temp_file.name

    def speech_to_text(self, audio_file_path):
        """Convert speech to text using Azure OpenAI Whisper"""
        try:
            print("🔄 Converting speech to text...")
            
            with open(audio_file_path, "rb") as audio_file:
                transcript = self.azure_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file
                )
            
            text = transcript.text
            print(f"📝 Transcribed: {text}")
            return text
            
        except Exception as e:
            print(f"❌ Speech-to-text error: {e}")
            return None

    def get_medical_response(self, question):
        """Get response from medibot server"""
        try:
            print("🏥 Getting medical response...")
            
            response = requests.post(
                f"{self.medibot_url}/chat",
                json={"message": question},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                return data["response"]
            else:
                return "Sorry, I'm having trouble accessing my medical knowledge right now."
                
        except Exception as e:
            print(f"❌ Medibot error: {e}")
            return "Sorry, I'm having trouble connecting to my medical database."

    def text_to_speech(self, text):
        """Convert text to speech using ElevenLabs"""
        try:
            print("🔊 Converting text to speech...")
            
            # Generate audio using the new ElevenLabs API
            audio = self.elevenlabs_client.generate(
                text=text,
                voice=self.voice_id,
                model="eleven_monolingual_v1"
            )
            
            # Save to temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            
            # Write audio data to file
            with open(temp_file.name, 'wb') as f:
                for chunk in audio:
                    f.write(chunk)
            
            return temp_file.name
            
        except Exception as e:
            print(f"❌ Text-to-speech error: {e}")
            return None

    def play_audio(self, audio_file_path):
        """Play audio file"""
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(audio_file_path)
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
                
        except ImportError:
            print("❌ pygame not installed. Install with: pip install pygame")
        except Exception as e:
            print(f"❌ Audio playback error: {e}")

    def cleanup_temp_files(self, *file_paths):
        """Clean up temporary files"""
        for file_path in file_paths:
            if file_path and os.path.exists(file_path):
                os.unlink(file_path)

    def voice_chat_session(self):
        """Main voice chat loop"""
        print("\n🎤 Starting Medical Voice Chat Session")
        print("Instructions:")
        print("- Press Enter to start recording")
        print("- Press Ctrl+C while recording to stop")
        print("- Type 'quit' to exit")
        
        while True:
            try:
                user_input = input("\n🎤 Press Enter to record (or 'quit' to exit): ")
                
                if user_input.lower() == 'quit':
                    print("👋 Goodbye! Stay healthy!")
                    break
                
                # Record audio
                audio_file = self.record_audio()
                
                # Convert speech to text
                question = self.speech_to_text(audio_file)
                
                if question:
                    # Get medical response
                    response = self.get_medical_response(question)
                    
                    print(f"\n🤖 Dr. Robot: {response}")
                    
                    # Convert response to speech
                    speech_file = self.text_to_speech(response)
                    
                    if speech_file:
                        print("🔊 Playing response...")
                        self.play_audio(speech_file)
                        
                        # Cleanup
                        self.cleanup_temp_files(speech_file)
                
                # Cleanup audio file
                self.cleanup_temp_files(audio_file)
                
            except KeyboardInterrupt:
                print("\n👋 Voice chat session ended")
                break
            except Exception as e:
                print(f"❌ Error in voice chat: {e}")

    def test_voice_components(self):
        """Test all voice components"""
        print("\n🧪 Testing Voice Components...")
        
        # Test text-to-speech
        test_text = "Hello! I am Dr. Robot, your medical voice assistant. How can I help you today?"
        print("🔊 Testing text-to-speech...")
        
        speech_file = self.text_to_speech(test_text)
        if speech_file:
            print("✅ Text-to-speech working")
            self.play_audio(speech_file)
            self.cleanup_temp_files(speech_file)
        else:
            print("❌ Text-to-speech failed")
        
        # Test medibot connection
        print("🏥 Testing medibot connection...")
        response = self.get_medical_response("What is diabetes?")
        if "diabetes" in response.lower():
            print("✅ Medibot connection working")
        else:
            print("❌ Medibot connection failed")
        
        print("🧪 Component testing complete!")

def main():
    """Main function"""
    voicebot = MedicalVoiceBot()
    
    while True:
        print("\n🏥 Medical VoiceBot Menu:")
        print("1. Start Voice Chat Session")
        print("2. Test Voice Components")
        print("3. Exit")
        
        choice = input("Choose an option (1-3): ")
        
        if choice == "1":
            voicebot.voice_chat_session()
        elif choice == "2":
            voicebot.test_voice_components()
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()