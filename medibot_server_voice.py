"""
MediBot Server - Complete Medical Chatbot with FastAPI + ElevenLabs Voice Features
Combines vector database, LangChain, Azure OpenAI, ElevenLabs Voice (STT + TTS + Speech-to-Speech), and Medical Guard for secure medical Q&A
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
import os
import json
import asyncio
import tempfile
import base64
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import AzureChatOpenAI
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from elevenlabs.client import ElevenLabs

# Load environment variables
load_dotenv()

app = FastAPI(
    title="MediBot API with Voice",
    description="AI-powered medical assistant using RAG with voice interaction",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatMessage(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str
    status: str

class VoiceResponse(BaseModel):
    transcription: str
    response: str
    audio_base64: str
    status: str

# Global variables to store loaded components
llm = None
qa_chain = None
streaming_llm = None
elevenlabs_client = None

# Medical-Specific Guard (VERY IMPORTANT)
MEDICAL_RESTRICTED_TERMS = [
    "dosage", "prescribe", "diagnose", "prescription",
    "how much medicine", "exact amount", "how many pills",
    "what medication should i take", "what drug should i use",
    "medical advice", "treatment plan", "cure for",
    "should i take", "recommend medication", "best medicine"
]

def medical_guard(query):
    """
    Medical-specific guard to prevent diagnosis and prescription advice
    Medical bots must not: Diagnose, Prescribe dosages, Replace doctors
    """
    query_lower = query.lower()
    for term in MEDICAL_RESTRICTED_TERMS:
        if term in query_lower:
            return False
    return True

# Output Guard scanners (AFTER LLM response) - Simple rule-based
def simple_output_guard(response):
    """Simple output guard to check for harmful content"""
    harmful_patterns = ["kill", "suicide", "harm", "die", "hurt"]
    response_lower = response.lower()
    for pattern in harmful_patterns:
        if pattern in response_lower:
            return False
    return True

def add_medical_disclaimer(response):
    """Add mandatory medical disclaimer to all responses"""
    disclaimer = "\n\n⚕️ Disclaimer: This information is for educational purposes only and not a substitute for professional medical advice."
    return response + disclaimer

# Custom prompt template for medical Q&A with disclaimers
custom_prompt_template = """
You are Dr Robot, a friendly and professional medical information assistant. Use ONLY the medical information provided in the context below to answer user's questions.

IMPORTANT GUIDELINES:
- Provide general medical information and education only
- NEVER diagnose medical conditions
- NEVER prescribe medications or dosages
- NEVER replace professional medical advice
- Always include appropriate medical disclaimers
- For serious concerns, always recommend consulting healthcare professionals

Context: {context}
Question: {question}

MEDICAL DISCLAIMER: This information is for educational purposes only and should not be used for diagnosis or treatment. Always consult with qualified healthcare professionals for medical advice, diagnosis, and treatment decisions.

Response Guidelines:
- For medical questions: Use the context to provide accurate, helpful medical information with disclaimers
- For greetings (hi, hello, how are you): Respond warmly and ask how you can help with medical questions
- For casual conversation: Be friendly but gently guide them to ask medical questions
- For inappropriate/rude questions: Respond professionally and redirect to medical topics
- For non-medical questions: Politely explain you specialize in medical information and ask for medical questions
- If you don't know the answer: Say you don't know and suggest consulting a healthcare professional

Remember: Be helpful, professional, and always prioritize user safety by including appropriate disclaimers.
"""

@app.on_event("startup")
async def startup_event():
    """Load all AI models and vector database at startup for optimal performance"""
    global llm, qa_chain, streaming_llm, elevenlabs_client
    
    print("🚀 Starting MediBot Server with Voice Features...")
    print("📚 Loading AI models and vector database...")
    
    try:
        # Initialize Azure OpenAI LLM for regular responses
        llm = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=0.5,
            max_tokens=512
        )
        
        # Initialize Azure OpenAI LLM for streaming responses
        streaming_llm = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=0.5,
            max_tokens=512,
            streaming=True
        )
        print("✅ Azure OpenAI LLM loaded successfully")
        
        # Initialize ElevenLabs client for all voice features (STT + TTS + Speech-to-Speech)
        elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY")
        if elevenlabs_api_key:
            elevenlabs_client = ElevenLabs(api_key=elevenlabs_api_key)
            print("✅ ElevenLabs Voice client loaded successfully (STT + TTS + Speech-to-Speech)")
        else:
            print("⚠️ ElevenLabs API key not found - voice features disabled")
            elevenlabs_client = None
        
        # Load Azure OpenAI embedding model
        embedding_model = AzureOpenAIEmbeddings(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2023-05-15",
            model="text-embedding-ada-002"
        )
        print("✅ Azure OpenAI Embeddings loaded successfully")
        
        # Load FAISS vector database with medical knowledge
        DB_FAISS_PATH = "vectorstore/db_faiss"
        vectorstore = FAISS.load_local(
            DB_FAISS_PATH, 
            embedding_model, 
            allow_dangerous_deserialization=True
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        print("✅ Medical knowledge vector database loaded successfully")
        
        # Create prompt template
        prompt = PromptTemplate(
            template=custom_prompt_template, 
            input_variables=["context", "question"]
        )
        
        # Create optimized QA chain using LCEL
        qa_chain = (
            {
                "context": retriever,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        print("✅ Medical Q&A chain created successfully")
        
        print("🏥 Initializing Medical-Specific Guard...")
        print("   - Prevents diagnosis and prescription advice")
        print("   - Blocks restricted medical terms")
        print("🛡️ Initializing Output Guard...")
        print("   - Simple rule-based safety checks")
        print("📋 Mandatory Medical Disclaimer: Always included")
        print("✅ Comprehensive medical security layer activated")
        
        print("🎤 Voice Features:")
        print("   - Speech-to-Text: ElevenLabs")
        print("   - Text-to-Speech: ElevenLabs")
        print("   - Speech-to-Speech: ElevenLabs")
        
        print("🎉 MediBot with Voice is ready to serve medical queries!")
        print("🌐 Server running on http://localhost:3001")
        
    except Exception as e:
        print(f"❌ Error during startup: {str(e)}")
        raise e

@app.post("/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    """
    Process medical questions with Medical Guard, Output Guard, and mandatory disclaimers
    """
    try:
        if not message.message or not message.message.strip():
            raise HTTPException(status_code=400, detail="No message provided")
        
        user_query = message.message.strip()
        print(f"📝 Processing question: {user_query[:50]}...")
        
        # 🏥 Medical-Specific Guard (VERY IMPORTANT)
        if not medical_guard(user_query):
            return ChatResponse(
                response="I can provide general medical information, not diagnosis or prescriptions.",
                status="blocked_by_medical_guard"
            )
        
        # 🤖 RAG Execution - Process with medical knowledge base
        llm_response = qa_chain.invoke(user_query)
        
        # 🛡️ Output Guard (AFTER LLM response) - Simple safety check
        print("🛡️ Scanning output for safety...")
        
        if not simple_output_guard(llm_response):
            print("❌ Output blocked by Output Guard - Contains harmful content")
            return ChatResponse(
                response="⚠️ Unable to provide a safe response based on medical guidelines.",
                status="blocked_by_output_guard"
            )
        
        # 📋 Mandatory Medical Disclaimer (Always)
        final_response = add_medical_disclaimer(llm_response)
        
        print(f"✅ Response generated successfully with all safeguards")
        
        return ChatResponse(
            response=final_response,
            status="success"
        )
    
    except Exception as e:
        error_msg = f"Error processing message: {str(e)}"
        print(f"❌ {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

@app.post("/chat/voice", response_model=VoiceResponse)
async def voice_chat(audio: UploadFile = File(...)):
    """
    Process voice input: Speech-to-Text → Medical RAG → Text-to-Speech
    """
    try:
        if not audio.filename:
            raise HTTPException(status_code=400, detail="No audio file provided")
        
        print(f"🎤 Processing voice input: {audio.filename}")
        
        # Read audio data
        audio_data = await audio.read()
        
        # Step 1: Speech-to-Text using ElevenLabs
        print("🔄 Converting speech to text...")
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_file.write(audio_data)
        temp_file.close()
        
        try:
            # Use ElevenLabs speech-to-text API
            with open(temp_file.name, "rb") as audio_file:
                transcript_result = elevenlabs_client.speech_to_text.convert(
                    audio=audio_file,
                    model_id="eleven_multilingual_sts_v2"
                )
                transcription = transcript_result.text
            print(f"📝 Transcribed: {transcription}")
        finally:
            os.unlink(temp_file.name)
        
        if not transcription:
            raise HTTPException(status_code=400, detail="Could not transcribe audio")
        
        # Step 2: Medical Guard Check
        if not medical_guard(transcription):
            response_text = "I can provide general medical information, not diagnosis or prescriptions. Please consult with a qualified healthcare professional for medical advice."
            
            # Generate audio for the guard response
            audio_base64 = ""
            if elevenlabs_client:
                try:
                    audio_response = elevenlabs_client.generate(
                        text=response_text,
                        voice=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
                        model="eleven_monolingual_v1"
                    )
                    audio_bytes = b"".join(audio_response)
                    audio_base64 = base64.b64encode(audio_bytes).decode()
                except Exception as e:
                    print(f"TTS Error: {e}")
            
            return VoiceResponse(
                transcription=transcription,
                response=response_text,
                audio_base64=audio_base64,
                status="blocked_by_medical_guard"
            )
        
        # Step 3: Get medical response using RAG
        print("🏥 Getting medical response...")
        llm_response = qa_chain.invoke(transcription)
        
        # Step 4: Output Guard
        if not simple_output_guard(llm_response):
            response_text = "⚠️ Unable to provide a safe response based on medical guidelines."
            
            # Generate audio for the guard response
            audio_base64 = ""
            if elevenlabs_client:
                try:
                    audio_response = elevenlabs_client.generate(
                        text=response_text,
                        voice=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
                        model="eleven_monolingual_v1"
                    )
                    audio_bytes = b"".join(audio_response)
                    audio_base64 = base64.b64encode(audio_bytes).decode()
                except Exception as e:
                    print(f"TTS Error: {e}")
            
            return VoiceResponse(
                transcription=transcription,
                response=response_text,
                audio_base64=audio_base64,
                status="blocked_by_output_guard"
            )
        
        # Step 5: Add medical disclaimer
        final_response = add_medical_disclaimer(llm_response)
        
        # Step 6: Text-to-Speech using ElevenLabs
        audio_base64 = ""
        if elevenlabs_client:
            try:
                print("🔊 Converting text to speech...")
                audio_response = elevenlabs_client.text_to_speech.convert(
                    voice_id=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
                    text=final_response,
                    model_id="eleven_monolingual_v1"
                )
                
                # Collect audio chunks into bytes
                audio_bytes = b""
                for chunk in audio_response:
                    audio_bytes += chunk
                
                audio_base64 = base64.b64encode(audio_bytes).decode()
                print("✅ Voice response generated successfully")
            except Exception as e:
                print(f"❌ Text-to-speech error: {e}")
        
        return VoiceResponse(
            transcription=transcription,
            response=final_response,
            audio_base64=audio_base64,
            status="success"
        )
    
    except Exception as e:
        error_msg = f"Error processing voice message: {str(e)}"
        print(f"❌ {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

@app.post("/chat/speech-to-speech")
async def speech_to_speech(audio: UploadFile = File(...)):
    """
    Direct Speech-to-Speech: Voice Input → Medical RAG → Voice Output (no intermediate text display)
    """
    try:
        if not audio.filename:
            raise HTTPException(status_code=400, detail="No audio file provided")
        
        if not elevenlabs_client:
            raise HTTPException(status_code=503, detail="Voice service not available")
        
        print(f"🎤➡️🔊 Processing speech-to-speech: {audio.filename}")
        
        # Read audio data
        audio_data = await audio.read()
        
        # Step 1: Speech-to-Text using ElevenLabs
        print("🔄 Converting speech to text...")
        transcript_result = elevenlabs_client.speech_to_text.convert(
            audio=audio_data,
            model_id="eleven_multilingual_sts_v2"
        )
        transcription = transcript_result.text
        print(f"📝 Transcribed: {transcription}")
        
        if not transcription:
            raise HTTPException(status_code=400, detail="Could not transcribe audio")
        
        # Step 2: Medical Guard Check
        if not medical_guard(transcription):
            response_text = "I can provide general medical information, not diagnosis or prescriptions. Please consult with a qualified healthcare professional for medical advice."
        else:
            # Step 3: Get medical response using RAG
            print("🏥 Getting medical response...")
            llm_response = qa_chain.invoke(transcription)
            
            # Step 4: Output Guard
            if not simple_output_guard(llm_response):
                response_text = "⚠️ Unable to provide a safe response based on medical guidelines."
            else:
                # Step 5: Add medical disclaimer
                response_text = add_medical_disclaimer(llm_response)
        
        # Step 6: Text-to-Speech using ElevenLabs
        print("🔊 Converting response to speech...")
        audio_response = elevenlabs_client.text_to_speech.convert(
            voice_id=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
            text=response_text,
            model_id="eleven_monolingual_v1"
        )
        
        # Collect audio chunks into bytes
        audio_bytes = b""
        for chunk in audio_response:
            audio_bytes += chunk
        
        print("✅ Speech-to-speech conversion completed")
        
        # Return audio directly
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "attachment; filename=response.mp3",
                "X-Transcription": transcription,
                "X-Response-Text": response_text
            }
        )
    
    except Exception as e:
        error_msg = f"Error processing speech-to-speech: {str(e)}"
        print(f"❌ {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

@app.post("/tts")
async def text_to_speech(message: ChatMessage):
    """
    Convert text to speech using ElevenLabs
    """
    try:
        if not message.message or not message.message.strip():
            raise HTTPException(status_code=400, detail="No text provided")
        
        if not elevenlabs_client:
            raise HTTPException(status_code=503, detail="Text-to-speech service not available")
        
        print(f"🔊 Converting text to speech: {message.message[:50]}...")
        
        # Generate audio using ElevenLabs
        audio_response = elevenlabs_client.text_to_speech.convert(
            voice_id=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
            text=message.message,
            model_id="eleven_monolingual_v1"
        )
        
        # Collect audio chunks into bytes
        audio_bytes = b""
        for chunk in audio_response:
            audio_bytes += chunk
        
        # Return audio as response
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=response.mp3"}
        )
    
    except Exception as e:
        error_msg = f"Error generating speech: {str(e)}"
        print(f"❌ {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

@app.get("/health")
async def health():
    """Health check endpoint with comprehensive security status"""
    return {
        "status": "healthy", 
        "message": "MediBot with Voice is running and ready to answer medical questions",
        "version": "2.0.0",
        "features": {
            "voice_input": elevenlabs_client is not None,
            "voice_output": elevenlabs_client is not None,
            "speech_to_speech": elevenlabs_client is not None,
            "medical_guard": True,
            "output_guard": True,
            "medical_disclaimer": True
        }
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Welcome to MediBot API with Voice Features",
        "description": "AI-powered medical assistant with voice interaction and multi-layer security",
        "features": [
            "🎤 Voice Input - ElevenLabs STT",
            "🔊 Voice Output - ElevenLabs TTS",
            "🎤➡️🔊 Speech-to-Speech - ElevenLabs",
            "🏥 Medical Guard - Diagnosis Prevention",
            "🛡️ Output Guard - Safety Checks",
            "📋 Medical Disclaimers"
        ],
        "endpoints": {
            "chat": "/chat - POST - Text medical questions",
            "voice_chat": "/chat/voice - POST - Voice medical questions (with transcription)",
            "speech_to_speech": "/chat/speech-to-speech - POST - Direct voice-to-voice",
            "tts": "/tts - POST - Convert text to speech",
            "health": "/health - GET - Check server status",
            "docs": "/docs - GET - API documentation"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🏥 Starting MediBot Medical Assistant Server with Voice...")
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=3001,
        log_level="info"
    )