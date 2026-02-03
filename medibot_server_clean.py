"""
MediBot Server - Complete Medical Chatbot with FastAPI + ElevenLabs Voice Features
Combines vector database, LangChain, Azure OpenAI, ElevenLabs Voice (STT + TTS), and Medical Guard for secure medical Q&A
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

# Harmful content detection
HARMFUL_TERMS = [
    "kill", "murder", "suicide", "harm", "hurt", "violence", 
    "weapon", "bomb", "poison", "drug abuse", "overdose"
]

def medical_guard(query):
    """
    Medical-specific guard to prevent diagnosis and prescription advice
    """
    query_lower = query.lower()
    for term in MEDICAL_RESTRICTED_TERMS:
        if term in query_lower:
            return False
    return True

def safety_guard(query):
    """
    Safety guard to detect harmful content
    """
    query_lower = query.lower()
    for term in HARMFUL_TERMS:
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
You are Dr Robot, a medical information assistant. Use the medical information provided in the context to answer questions.

Context: {context}
Question: {question}

Guidelines:
- Provide helpful medical information from the context
- Keep responses concise and focused
- For greetings, respond briefly and ask how you can help
- Always end with: "⚕️ Disclaimer: This information is for educational purposes only and not a substitute for professional medical advice."

Answer:"""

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
        
        # Initialize ElevenLabs client for all voice features (STT + TTS)
        elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY")
        if elevenlabs_api_key:
            elevenlabs_client = ElevenLabs(api_key=elevenlabs_api_key)
            print("✅ ElevenLabs Voice client loaded successfully (STT + TTS)")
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
        
        # Medical-Specific Guard
        if not medical_guard(user_query):
            return ChatResponse(
                response="I can provide general medical information, not diagnosis or prescriptions. Please consult with a qualified healthcare professional for medical advice.",
                status="blocked_by_medical_guard"
            )
        
        # Safety Guard
        if not safety_guard(user_query):
            return ChatResponse(
                response="I'm a medical assistant and can only help with health-related questions. Please ask me about medical conditions, symptoms, or general health information.",
                status="blocked_by_safety_guard"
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

@app.post("/chat/stream")
async def chat_stream(message: ChatMessage):
    """
    Process medical questions with streaming responses
    """
    try:
        if not message.message or not message.message.strip():
            raise HTTPException(status_code=400, detail="No message provided")
        
        user_query = message.message.strip()
        print(f"📝 Processing streaming question: {user_query[:50]}...")
        
        # Medical-Specific Guard
        if not medical_guard(user_query):
            async def guard_response():
                response = "I can provide general medical information, not diagnosis or prescriptions. Please consult with a qualified healthcare professional for medical advice."
                yield f"data: {json.dumps({'content': response, 'done': True, 'status': 'blocked_medical'})}\n\n"
            
            return StreamingResponse(
                guard_response(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "Content-Type": "text/event-stream",
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        # Safety Guard
        if not safety_guard(user_query):
            async def safety_response():
                response = "I'm a medical assistant and can only help with health-related questions. Please ask me about medical conditions, symptoms, or general health information."
                yield f"data: {json.dumps({'content': response, 'done': True, 'status': 'blocked_safety'})}\n\n"
            
            return StreamingResponse(
                safety_response(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "Content-Type": "text/event-stream",
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "*",
                }
            )
        
        async def generate_stream():
            try:
                # Get context using the retriever
                DB_FAISS_PATH = "vectorstore/db_faiss"
                embedding_model = AzureOpenAIEmbeddings(
                    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                    api_version="2023-05-15",
                    model="text-embedding-ada-002"
                )
                vectorstore = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
                retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                
                # Get relevant context
                docs = retriever.invoke(user_query)
                context = "\n".join([doc.page_content for doc in docs])
                
                # Create formatted prompt
                formatted_prompt = custom_prompt_template.format(
                    context=context, 
                    question=user_query
                )
                
                # Stream response using streaming LLM
                async for chunk in streaming_llm.astream(formatted_prompt):
                    if hasattr(chunk, 'content') and chunk.content:
                        # Send each chunk as Server-Sent Event
                        yield f"data: {json.dumps({'content': chunk.content, 'done': False})}\n\n"
                        await asyncio.sleep(0.01)  # Small delay for better UX
                
                # Send completion signal
                yield f"data: {json.dumps({'content': '', 'done': True, 'status': 'success'})}\n\n"
                print("✅ Streaming response completed")
                
            except Exception as e:
                error_msg = str(e)
                print(f"❌ {error_msg}")
                
                # Handle Azure OpenAI content filtering
                if "content_filter" in error_msg or "ResponsibleAIPolicyViolation" in error_msg:
                    safety_msg = "I'm a medical assistant focused on health information. Please ask me about medical conditions, symptoms, treatments, or general health topics."
                    yield f"data: {json.dumps({'content': safety_msg, 'done': True, 'status': 'content_filtered'})}\n\n"
                else:
                    yield f"data: {json.dumps({'error': 'Sorry, I encountered an error. Please try again.', 'done': True})}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Type": "text/event-stream",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )
    
    except Exception as e:
        error_msg = f"Error processing streaming message: {str(e)}"
        print(f"❌ {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

@app.post("/chat/speech-to-speech")
async def speech_to_speech(audio: UploadFile = File(...)):
    """
    Direct Speech-to-Speech: Voice Input → Medical RAG → Voice Output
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
        
        # Create a BytesIO object from audio data for ElevenLabs API
        from io import BytesIO
        audio_file = BytesIO(audio_data)
        
        transcript_result = elevenlabs_client.speech_to_text.convert(
            file=audio_file,  # Use 'file' parameter instead of 'audio'
            model_id="scribe_v2"  # Free tier STT model
        )
        transcription = transcript_result.text
        print(f"📝 Transcribed: {transcription}")
        
        if not transcription:
            raise HTTPException(status_code=400, detail="Could not transcribe audio")
        
        # Step 2: Safety Guards
        if not safety_guard(transcription):
            response_text = "I'm a medical assistant and can only help with health-related questions. Please ask me about medical conditions, symptoms, or general health information."
        elif not medical_guard(transcription):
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
            model_id="eleven_turbo_v2_5"  # Free tier model
        )
        
        # Collect audio chunks into bytes
        audio_bytes = b""
        for chunk in audio_response:
            audio_bytes += chunk
        
        print("✅ Speech-to-speech conversion completed")
        
        # Encode text for headers using base64 to handle Unicode
        import base64
        transcription_b64 = base64.b64encode(transcription.encode('utf-8')).decode('ascii')
        response_text_b64 = base64.b64encode(response_text.encode('utf-8')).decode('ascii')
        
        # Return audio directly with base64 encoded headers
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "attachment; filename=response.mp3",
                "X-Transcription-B64": transcription_b64,
                "X-Response-Text-B64": response_text_b64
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
            model_id="eleven_turbo_v2_5"  # Free tier model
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