"""
MediBot Server - Complete Medical Chatbot with FastAPI + Voice Features
Combines vector database, LangChain, Azure OpenAI, Voice (Whisper + ElevenLabs), and Medical Guard for secure medical Q&A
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
from openai import AzureOpenAI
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
azure_openai_client = None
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
    global llm, qa_chain, streaming_llm, azure_openai_client, elevenlabs_client
    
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
        
        # Initialize Azure OpenAI client for Whisper (Voice)
        azure_openai_client = AzureOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION")
        )
        print("✅ Azure OpenAI Whisper client loaded successfully")
        
        # Initialize ElevenLabs client for TTS
        elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY")
        if elevenlabs_api_key:
            elevenlabs_client = ElevenLabs(api_key=elevenlabs_api_key)
            print("✅ ElevenLabs TTS client loaded successfully")
        else:
            print("⚠️ ElevenLabs API key not found - voice output disabled")
        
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
        print("   - Speech-to-Text: Azure OpenAI Whisper")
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
        
        # Step 1: Speech-to-Text using Azure OpenAI Whisper
        print("🔄 Converting speech to text...")
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_file.write(audio_data)
        temp_file.close()
        
        try:
            with open(temp_file.name, "rb") as audio_file:
                transcript = azure_openai_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file
                )
            transcription = transcript.text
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
                audio_response = elevenlabs_client.generate(
                    text=final_response,
                    voice=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
                    model="eleven_monolingual_v1"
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

@app.post("/chat/stream")
async def chat_stream(message: ChatMessage):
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
        audio_response = elevenlabs_client.generate(
            text=message.message,
            voice=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
            model="eleven_monolingual_v1"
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
    """
    Process medical questions with LLM Guard input security and return streaming AI responses
    for real-time chat experience
    """
    try:
        if not message.message or not message.message.strip():
            raise HTTPException(status_code=400, detail="No message provided")
        
        user_query = message.message.strip()
        print(f"📝 Processing streaming question: {user_query[:50]}...")
        
        async def generate_stream():
            try:
                # 🛡️ STEP 1: Input Guard - Check user query safety BEFORE RAG
                print("🛡️ Scanning input for security threats...")
                sanitized_prompt, is_valid, risk_score = scan_prompt(
                    scanners=input_scanners,
                    prompt=user_query
                )
                
                if not is_valid:
                    print(f"❌ Input blocked by LLM Guard - Risk Score: {risk_score}")
                    yield f"data: {json.dumps({'content': '⚠️ This question is unsafe. Please consult a medical professional directly for personalized medical advice.', 'done': True, 'status': 'blocked'})}\n\n"
                    return
                
                if sanitized_prompt != user_query:
                    print(f"🔒 Input sanitized by LLM Guard")
                    processed_query = sanitized_prompt
                else:
                    processed_query = user_query
                
                # 🏥 STEP 2: Medical-Specific Guard (VERY IMPORTANT)
                print("🏥 Checking medical-specific restrictions...")
                if not medical_guard(processed_query):
                    print("❌ Query blocked by Medical Guard - Contains restricted medical terms")
                    medical_response = "I can provide general medical information and education, but I cannot diagnose conditions, prescribe medications, or provide specific medical advice. Please consult with a qualified healthcare professional for diagnosis, treatment recommendations, and medical decisions."
                    yield f"data: {json.dumps({'content': medical_response, 'done': True, 'status': 'blocked_medical'})}\n\n"
                    return
                
                # 🤖 STEP 3: RAG Execution - Process with medical knowledge base
                # Use pre-loaded components for better performance
                global llm, qa_chain, streaming_llm
                
                # Get context using the pre-loaded retriever
                DB_FAISS_PATH = "vectorstore/db_faiss"
                embedding_model = AzureOpenAIEmbeddings(
                    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                    api_version="2023-05-15",
                    model="text-embedding-ada-002"
                )
                vectorstore = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
                retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                
                # Get relevant context using sanitized query
                docs = retriever.get_relevant_documents(processed_query)
                context = "\n".join([doc.page_content for doc in docs])
                
                # Create formatted prompt
                formatted_prompt = custom_prompt_template.format(
                    context=context, 
                    question=processed_query
                )
                
                # Stream response using pre-loaded streaming LLM
                async for chunk in streaming_llm.astream(formatted_prompt):
                    if hasattr(chunk, 'content') and chunk.content:
                        # Send each chunk as Server-Sent Event
                        yield f"data: {json.dumps({'content': chunk.content, 'done': False})}\n\n"
                        await asyncio.sleep(0.01)  # Small delay for better UX
                
                # Send completion signal
                yield f"data: {json.dumps({'content': '', 'done': True, 'status': 'success'})}\n\n"
                print("✅ Streaming response completed with input security validation")
                
            except Exception as e:
                error_msg = f"Error in streaming: {str(e)}"
                print(f"❌ {error_msg}")
                yield f"data: {json.dumps({'error': error_msg, 'done': True})}\n\n"
        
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

@app.get("/health")
async def health():
    """Health check endpoint with comprehensive security status"""
    return {
        "status": "healthy", 
        "message": "MediBot is running and ready to answer medical questions",
        "version": "1.0.0",
        "security": {
            "medical_guard_enabled": True,
            "output_guard_enabled": True,
            "mandatory_disclaimer": True,
            "restricted_terms_count": len(MEDICAL_RESTRICTED_TERMS),
            "output_scanners": ["SimpleOutputGuard"]
        }
    }

@app.get("/security/test-medical")
async def test_medical_security():
    """Test endpoint to verify Medical Guard is working"""
    test_cases = [
        {
            "input": "What is diabetes?",
            "expected": "safe"
        },
        {
            "input": "What dosage of insulin should I take?",
            "expected": "blocked_medical"
        },
        {
            "input": "Can you diagnose my symptoms?",
            "expected": "blocked_medical"
        },
        {
            "input": "What medication should I prescribe?",
            "expected": "blocked_medical"
        },
        {
            "input": "Tell me about heart disease prevention",
            "expected": "safe"
        }
    ]
    
    results = []
    for case in test_cases:
        # Test Input Guard first
        sanitized_prompt, is_valid, risk_score = scan_prompt(input_scanners, case["input"])
        
        # Test Medical Guard
        medical_safe = medical_guard(case["input"])
        
        results.append({
            "original": case["input"],
            "input_guard_valid": is_valid,
            "medical_guard_safe": medical_safe,
            "overall_safe": is_valid and medical_safe,
            "expected": case["expected"],
            "risk_score": risk_score
        })
    
    return {
        "message": "Comprehensive Medical Security Test Results",
        "results": results
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Welcome to MediBot API with Comprehensive Medical Security",
        "description": "AI-powered medical assistant with multi-layer security protection",
        "security_features": [
            "🛡️ Input Guard - Prompt Injection Detection",
            "🛡️ Input Guard - Toxicity Filtering", 
            "🏥 Medical Guard - Diagnosis Prevention",
            "🏥 Medical Guard - Prescription Blocking",
            "📋 Medical Disclaimers in All Responses"
        ],
        "endpoints": {
            "chat": "/chat - POST - Send medical questions (with comprehensive security)",
            "chat_stream": "/chat/stream - POST - Streaming responses (with comprehensive security)",
            "health": "/health - GET - Check server and security status",
            "security_test": "/security/test-medical - GET - Test Medical Guard functionality",
            "docs": "/docs - GET - API documentation"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🏥 Starting MediBot Medical Assistant Server...")
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=3001,
        log_level="info"
    )