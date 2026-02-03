import { useState, useEffect, useRef } from 'react'
import Lottie from 'lottie-react'
import doctorAnimation from './assets/doctor-lottie.json'

const App = () => {
  const [messages, setMessages] = useState([
    {
      id: 1,
      text: "Hi! I'm your virtual medical assistant. How can I help you?",
      sender: 'bot',
      timestamp: '10:44'
    }
  ])

  const [inputMessage, setInputMessage] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const [mediaRecorder, setMediaRecorder] = useState(null)
  const [audioChunks, setAudioChunks] = useState([])
  const [recognition, setRecognition] = useState(null)
  const [isListening, setIsListening] = useState(false)
  const messagesEndRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  // Check microphone availability and setup speech recognition on component mount
  useEffect(() => {
    const checkMicrophone = async () => {
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          console.warn('⚠️ MediaDevices API not supported')
          return
        }
        
        // Test microphone access
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        console.log('✅ Microphone access available')
        stream.getTracks().forEach(track => track.stop()) // Stop the test stream
      } catch (error) {
        console.warn('⚠️ Microphone access test failed:', error)
      }
    }
    
    // Setup Web Speech API for real-time transcription
    const setupSpeechRecognition = () => {
      if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
        const speechRecognition = new SpeechRecognition()
        
        speechRecognition.continuous = true
        speechRecognition.interimResults = true
        speechRecognition.lang = 'en-US'
        
        speechRecognition.onstart = () => {
          console.log('🎤 Speech recognition started')
          setIsListening(true)
        }
        
        speechRecognition.onresult = (event) => {
          let finalTranscript = ''
          let interimTranscript = ''
          
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript
            if (event.results[i].isFinal) {
              finalTranscript += transcript
            } else {
              interimTranscript += transcript
            }
          }
          
          // Update input box with real-time transcription
          setInputMessage(finalTranscript + interimTranscript)
        }
        
        speechRecognition.onend = () => {
          console.log('🛑 Speech recognition ended')
          setIsListening(false)
        }
        
        speechRecognition.onerror = (event) => {
          console.error('❌ Speech recognition error:', event.error)
          setIsListening(false)
        }
        
        setRecognition(speechRecognition)
        console.log('✅ Speech recognition setup complete')
      } else {
        console.warn('⚠️ Speech recognition not supported in this browser')
      }
    }
    
    checkMicrophone()
    setupSpeechRecognition()
  }, [])

  const getTime = () =>
    new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

  const playAudio = (audioBase64) => {
    try {
      const audio = new Audio(`data:audio/mpeg;base64,${audioBase64}`)
      audio.play().catch(e => console.error('Audio playback failed:', e))
    } catch (error) {
      console.error('Error playing audio:', error)
    }
  }

  const sendMessage = async () => {
    if (!inputMessage.trim() || isLoading) return

    const userMsg = {
      id: Date.now(),
      text: inputMessage,
      sender: 'user',
      timestamp: getTime()
    }

    setMessages(prev => [...prev, userMsg])
    const currentMessage = inputMessage
    setInputMessage('')
    setIsLoading(true)

    // Add a placeholder message for the bot response
    const botMsgId = Date.now() + 1
    const botMsg = {
      id: botMsgId,
      text: '',
      sender: 'bot',
      timestamp: getTime()
    }
    setMessages(prev => [...prev, botMsg])

    try {
      // Use streaming endpoint for better UX
      const response = await fetch('http://localhost:3001/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: currentMessage })
      })

      if (!response.ok) {
        throw new Error('Network response was not ok')
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let accumulatedText = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        const chunk = decoder.decode(value)
        const lines = chunk.split('\n')

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6))
              if (data.content) {
                accumulatedText += data.content
                // Update the bot message with accumulated text
                setMessages(prev => prev.map(msg => 
                  msg.id === botMsgId 
                    ? { ...msg, text: accumulatedText }
                    : msg
                ))
              }
              if (data.done) {
                break
              }
            } catch (e) {
              // Ignore JSON parse errors for incomplete chunks
            }
          }
        }
      }
      
    } catch (error) {
      console.error('Error:', error)
      // Update bot message with error
      setMessages(prev => prev.map(msg => 
        msg.id === botMsgId 
          ? { ...msg, text: "Sorry, I'm having trouble connecting right now. Please try again later." }
          : msg
      ))
    } finally {
      setIsLoading(false)
    }
  }

  const startListening = () => {
    if (recognition && !isListening) {
      setInputMessage('') // Clear input box
      recognition.start()
    }
  }

  const stopListening = () => {
    if (recognition && isListening) {
      recognition.stop()
    }
  }

  const startRecording = async () => {
    try {
      console.log('🎤 Starting recording...')
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const recorder = new MediaRecorder(stream)
      const chunks = []

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunks.push(event.data)
        }
      }

      recorder.onstop = async () => {
        console.log('🛑 Recording stopped, processing audio...')
        const audioBlob = new Blob(chunks, { type: 'audio/wav' })
        console.log('📦 Audio blob created:', audioBlob.size, 'bytes')
        await processSpeechToSpeech(audioBlob)
        
        // Stop all tracks
        stream.getTracks().forEach(track => track.stop())
      }

      recorder.onerror = (event) => {
        console.error('❌ Recording error:', event.error)
        setIsRecording(false)
        alert('Recording failed: ' + event.error)
      }

      recorder.start()
      setMediaRecorder(recorder)
      setAudioChunks(chunks)
      setIsRecording(true)
      console.log('✅ Recording started successfully')
    } catch (error) {
      console.error('❌ Microphone access denied:', error)
      alert('Microphone access is required for voice input. Please allow microphone access and try again.')
    }
  }

  const stopRecording = () => {
    console.log('🛑 Stopping recording...')
    if (mediaRecorder && isRecording) {
      mediaRecorder.stop()
      setIsRecording(false)
      setMediaRecorder(null)
    }
  }

  const processSpeechToSpeech = async (audioBlob) => {
    if (isLoading) return

    console.log('🔄 Processing speech-to-speech...')
    setIsLoading(true)

    // Add user voice message placeholder
    const userMsg = {
      id: Date.now(),
      text: "🎤➡️🔊 Processing voice...",
      sender: 'user',
      timestamp: getTime()
    }
    setMessages(prev => [...prev, userMsg])

    try {
      const formData = new FormData()
      formData.append('audio', audioBlob, 'audio.wav')
      
      console.log('📤 Sending audio to server...')

      const response = await fetch('http://localhost:3001/chat/speech-to-speech', {
        method: 'POST',
        body: formData
      })

      console.log('📥 Server response:', response.status, response.statusText)

      if (!response.ok) {
        const errorText = await response.text()
        console.error('❌ Server error:', errorText)
        throw new Error(`Speech-to-speech processing failed: ${response.status} ${response.statusText}`)
      }

      // Get transcription and response text from base64 encoded headers
      const transcriptionB64 = response.headers.get('X-Transcription-B64')
      const responseTextB64 = response.headers.get('X-Response-Text-B64')
      
      // Decode base64 headers
      const transcription = transcriptionB64 ? atob(transcriptionB64) : 'Voice message'
      const responseText = responseTextB64 ? atob(responseTextB64) : 'Voice response'
      
      console.log('📝 Transcription:', transcription)
      console.log('💬 Response:', responseText)

      // Update user message with transcription
      setMessages(prev => prev.map(msg => 
        msg.id === userMsg.id 
          ? { ...msg, text: transcription }
          : msg
      ))

      // Add bot response
      const botMsg = {
        id: Date.now() + 1,
        text: responseText,
        sender: 'bot',
        timestamp: getTime()
      }
      setMessages(prev => [...prev, botMsg])

      // Play audio response
      console.log('🔊 Playing audio response...')
      const responseAudioBlob = await response.blob()
      const audioUrl = URL.createObjectURL(responseAudioBlob)
      const audio = new Audio(audioUrl)
      
      audio.onloadeddata = () => console.log('✅ Audio loaded successfully')
      audio.onerror = (e) => console.error('❌ Audio playback error:', e)
      
      await audio.play().catch(e => {
        console.error('❌ Audio playback failed:', e)
        // Don't show alert, just log the error
      })

    } catch (error) {
      console.error('❌ Speech-to-speech error:', error)
      // Update user message with error
      setMessages(prev => prev.map(msg => 
        msg.id === userMsg.id 
          ? { ...msg, text: "❌ Voice processing failed: " + error.message }
          : msg
      ))
    } finally {
      setIsLoading(false)
    }
  }

  const speakResponse = async (text) => {
    try {
      const response = await fetch('http://localhost:3001/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text })
      })

      if (response.ok) {
        const audioBlob = await response.blob()
        const audioUrl = URL.createObjectURL(audioBlob)
        const audio = new Audio(audioUrl)
        audio.play().catch(e => console.error('Audio playback failed:', e))
      }
    } catch (error) {
      console.error('Text-to-speech error:', error)
    }
  }

  return (
    <div className="min-h-screen bg-gray-100 flex flex-col">

      {/* 🔵 TOP CENTER HEADING */}
      <div className="text-center py-6">
        <h1 className="text-4xl font-bold text-blue-600">
          MediBot 🩺🎤
        </h1>
        <p className="text-gray-500 text-sm mt-1">
          Your AI-powered medical assistant with voice interaction
        </p>
      </div>

      {/* 🔵 MAIN CONTENT */}
      <div className="flex flex-1 items-center justify-between px-20 gap-20">

        {/* LOTTIE */}
        <div className="w-1/2 hidden md:block">
          <Lottie
            animationData={doctorAnimation}
            loop
            className="w-full h-full"
          />
        </div>

        {/* OPTIONAL DIVIDER */}
        <div className="hidden md:block w-px bg-gray-300 h-[70%] " />

        {/* CHAT CARD */}
        <div className="w-full max-w-md bg-white rounded-3xl shadow-2xl overflow-hidden">

          {/* Header */}
          <div className="bg-blue-600 text-white text-center py-4 font-semibold">
            Virtual Assistant
          </div>

          {/* Chat */}
          <div className="h-[28rem] overflow-y-auto p-4 space-y-4 bg-white">
            {messages.map(msg => (
              <div
                key={msg.id}
                className={`flex ${msg.sender === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div className="flex gap-2 max-w-[85%]">

                  {msg.sender === 'bot' && (
                    <div className="w-8 h-8 rounded-full bg-blue-600 text-white flex items-center justify-center text-sm">
                      🤖
                    </div>
                  )}

                  <div>
                    <div
                      className={`text-xs mb-1 ${
                        msg.sender === 'bot'
                          ? 'text-blue-600'
                          : 'text-right text-gray-500'
                      }`}
                    >
                      {msg.sender === 'bot' ? 'Dr Robot' : 'You'}
                    </div>

                    <div
                      className={`px-4 py-2 rounded-2xl text-sm ${
                        msg.sender === 'user'
                          ? 'bg-blue-600 text-white rounded-br-sm'
                          : 'bg-gray-200 text-black rounded-bl-sm'
                      }`}
                    >
                      {msg.text || (msg.sender === 'bot' && isLoading ? (
                        <div className="flex gap-1">
                          <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"></div>
                          <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{animationDelay: '0.1s'}}></div>
                          <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{animationDelay: '0.2s'}}></div>
                        </div>
                      ) : msg.text)}
                    </div>

                    <div className="text-[10px] text-gray-400 mt-1">
                      {msg.timestamp}
                    </div>
                  </div>
                </div>
              </div>
            ))}
            
            {/* Invisible div to scroll to */}
            <div ref={messagesEndRef} />
          </div>

          {/* Input */}
          <div className="p-4 border-t">
            {/* Voice Controls */}
            <div className="flex gap-2 mb-3 justify-center">
              <button
                onClick={isListening ? stopListening : startListening}
                disabled={isLoading || isRecording}
                className={`px-4 py-2 rounded-full text-sm font-medium transition-all duration-200 ${
                  isListening 
                    ? 'bg-green-500 text-white animate-pulse' 
                    : 'bg-green-100 text-green-600 hover:bg-green-200'
                } disabled:opacity-50 disabled:cursor-not-allowed`}
              >
                {isListening ? '🛑 Stop Listening' : '🎤 Voice to Text'}
              </button>

              <button
                onClick={isRecording ? stopRecording : startRecording}
                disabled={isLoading || isListening}
                className={`px-4 py-2 rounded-full text-sm font-medium transition-all duration-200 ${
                  isRecording 
                    ? 'bg-red-500 text-white animate-pulse' 
                    : 'bg-blue-100 text-blue-600 hover:bg-blue-200'
                } disabled:opacity-50 disabled:cursor-not-allowed`}
              >
                {isRecording ? '🛑 Stop Recording' : '🎤➡️🔊 Voice Chat'}
              </button>
              
              <button
                onClick={() => {
                  const lastBotMessage = messages.filter(m => m.sender === 'bot').pop()
                  if (lastBotMessage?.text) {
                    speakResponse(lastBotMessage.text)
                  }
                }}
                disabled={isLoading}
                className="px-4 py-2 rounded-full text-sm font-medium bg-purple-100 text-purple-600 hover:bg-purple-200 disabled:opacity-50 disabled:cursor-not-allowed transition-all duration-200"
              >
                🔊 Speak Last Response
              </button>
            </div>

            {/* Text Input */}
            <div className="flex gap-2">
              <input
                value={inputMessage}
                onChange={e => setInputMessage(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && sendMessage()}
                placeholder="Type a message or use voice input..."
                disabled={isLoading || isRecording}
                className="flex-1 bg-gray-100 rounded-full px-4 py-2 text-sm outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
              />
              <button
                onClick={sendMessage}
                disabled={isLoading || !inputMessage.trim() || isRecording}
                className="bg-blue-600 text-white rounded-full px-5 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                ➤
              </button>
            </div>

            {/* Status Messages */}
            {isListening && (
              <div className="text-center mt-2 text-sm text-green-600 animate-pulse">
                🎤 Listening... Speak now and see text appear in real-time
              </div>
            )}
            
            {isRecording && (
              <div className="text-center mt-2 text-sm text-red-600 animate-pulse">
                🎤➡️🔊 Recording for speech-to-speech... Click "Stop Recording" when finished
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

export default App