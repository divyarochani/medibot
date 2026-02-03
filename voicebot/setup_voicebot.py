"""
VoiceBot Setup Script
Installs dependencies and configures the voice assistant
"""

import subprocess
import sys
import os
from pathlib import Path

def install_package(package):
    """Install a Python package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def check_api_keys():
    """Check if required API keys are configured"""
    from dotenv import load_dotenv
    load_dotenv()
    
    required_keys = [
        "OPENAI_API_KEY",
        "ELEVENLABS_API_KEY"
    ]
    
    missing_keys = []
    for key in required_keys:
        if not os.getenv(key):
            missing_keys.append(key)
    
    if missing_keys:
        print("❌ Missing API keys:")
        for key in missing_keys:
            print(f"   - {key}")
        print("\nPlease add these to your .env file")
        return False
    
    print("✅ All required API keys found")
    return True

def main():
    print("🚀 Setting up Medical VoiceBot...")
    
    # Install dependencies
    print("\n📦 Installing Python dependencies...")
    
    dependencies = [
        "openai>=1.0.0",
        "elevenlabs>=0.2.26",
        "pyaudio>=0.2.11",
        "pygame>=2.5.0",
        "requests>=2.31.0",
        "python-dotenv>=1.0.0",
        "flask>=2.3.0",
        "flask-cors>=4.0.0",
        "pydub>=0.25.1",
        "numpy>=1.24.0"
    ]
    
    failed_installs = []
    for dep in dependencies:
        if not install_package(dep):
            failed_installs.append(dep)
    
    if failed_installs:
        print(f"\n❌ Failed to install: {', '.join(failed_installs)}")
        print("You may need to install these manually")
    
    # Check API keys
    print("\n🔑 Checking API keys...")
    if not check_api_keys():
        print("\n📝 To get API keys:")
        print("1. OpenAI API: https://platform.openai.com/api-keys")
        print("2. ElevenLabs API: https://elevenlabs.io/app/settings/api-keys")
        return
    
    # Test imports
    print("\n🧪 Testing imports...")
    try:
        import openai
        import elevenlabs
        import pyaudio
        import pygame
        print("✅ All imports successful")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return
    
    print("\n🎉 VoiceBot setup complete!")
    print("\nNext steps:")
    print("1. Start your medibot server: python medibot_server.py")
    print("2. Run the voice assistant:")
    print("   - Console version: python brain_of_doctor.py")
    print("   - Web version: python voicebot_web.py")
    print("\n🏥 Your medical voice assistant is ready!")

if __name__ == "__main__":
    main()