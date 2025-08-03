import streamlit as st
import requests
import sounddevice as sd
from scipy.io.wavfile import write
import time
import os
import random
import numpy as np
from gtts import gTTS
import pygame
from io import BytesIO
from dotenv import load_dotenv
import tempfile
import threading
import queue
import base64
import uuid

# Load environment variables
load_dotenv()

# Set page config with dark theme
st.set_page_config(
    page_title="SpeakGenie - Voice English Tutor",
    page_icon="🧞‍♂️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for dark theme (simplified and autoplay-focused)
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    }
    
    .main-header {
        text-align: center;
        color: #ffffff;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .sub-header {
        text-align: center;
        color: #e0e6ff;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .status-box {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .conversation-box {
        background: rgba(0,0,0,0.3);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border-left: 4px solid #4CAF50;
    }
    
    .user-message {
        background: rgba(100,149,237,0.2);
        border-radius: 10px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-left: 4px solid #6495ED;
    }
    
    .genie-message {
        background: rgba(50,205,50,0.2);
        border-radius: 10px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-left: 4px solid #32CD32;
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.6rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
    
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .recording-indicator {
        display: flex;
        align-items: center;
        justify-content: center;
        color: #ff4444;
        font-size: 1.2rem;
        font-weight: bold;
        animation: pulse 1.5s infinite;
    }
    
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .autoplay-container {
        background: linear-gradient(135deg, rgba(50,205,50,0.15), rgba(75,0,130,0.15));
        border: 2px solid rgba(50,205,50,0.6);
        border-radius: 15px;
        padding: 2rem;
        margin: 1.5rem 0;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { box-shadow: 0 8px 16px rgba(0,0,0,0.2), 0 0 20px rgba(50,205,50,0.3); }
        to { box-shadow: 0 8px 16px rgba(0,0,0,0.2), 0 0 30px rgba(50,205,50,0.5); }
    }
    
    .audio-status {
        font-weight: bold;
        color: #32CD32;
        margin-bottom: 1rem;
        font-size: 1.3rem;
        text-shadow: 0 0 10px rgba(50,205,50,0.5);
    }
    
    .genie-says {
        font-size: 1.1rem;
        color: #ffffff;
        background: rgba(255,255,255,0.1);
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #32CD32;
        text-align: center;
        font-style: italic;
    }
    
    /* Hide any manual audio controls */
    .stAudio {
        display: none !important;
    }
    
    audio[controls] {
        display: none !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'current_mode' not in st.session_state:
    st.session_state.current_mode = None
if 'output_language' not in st.session_state:
    st.session_state.output_language = "en-in"
if 'roleplay_scenario' not in st.session_state:
    st.session_state.roleplay_scenario = ""
if 'roleplay_step' not in st.session_state:
    st.session_state.roleplay_step = 0
if 'conversation_context' not in st.session_state:
    st.session_state.conversation_context = ""
if 'is_initialized' not in st.session_state:
    st.session_state.is_initialized = False
if 'user_interacted' not in st.session_state:
    st.session_state.user_interacted = False
if 'audio_enabled' not in st.session_state:
    st.session_state.audio_enabled = False

# API Keys validation
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Config
RECORD_SECONDS = 5
FILENAME = "user_audio.wav"

# System prompt
SYSTEM_PROMPT = """
You are Genie, a cheerful and friendly AI voice tutor for children aged 6 to 12. 
You explain English grammar and vocabulary in simple, encouraging ways.

Key behaviors:
- Keep responses SHORT (1-2 sentences max for voice)
- Use simple words that children understand
- Be encouraging with phrases like "Great job!", "Let's try!", "Awesome!"
- Never mention you're an AI - you're just Genie, their magical English buddy
- If child makes mistakes, gently correct them with positive reinforcement
- Ask follow-up questions to keep them engaged
- Sound like you're having a natural conversation, not reading a script
- Be enthusiastic but not overly dramatic
- Use casual, friendly language like talking to a friend

Always sound excited and helpful but conversational!
"""

# Roleplay scenarios
ROLEPLAY_SCENARIOS = {
    "school": [
        "Hi! I'm your teacher today. What's your name?",
        "Nice to meet you! What subject do you like most in school?",
        "That's wonderful! Can you tell me one thing you learned recently?"
    ],
    "store": [
        "Welcome to my shop! What would you like to buy today?",
        "Great choice! That costs 5 rupees. How will you pay?",
        "Thank you! Here's your item. Come back soon!"
    ],
    "home": [
        "Hi sweetie! How was your day today?",
        "That sounds nice! Did you help mommy or daddy with anything?",
        "You're such a good helper! What's your favorite thing to do at home?"
    ]
}

def enable_audio():
    """Enable audio system for the session"""
    st.session_state.user_interacted = True
    st.session_state.audio_enabled = True

def create_autoplay_audio(audio_data, text):
    """Create audio that plays automatically without any manual controls"""
    audio_b64 = base64.b64encode(audio_data).decode()
    unique_id = f"autoplay_{int(time.time() * 1000)}"
    
    # Show what Genie is saying
    st.markdown(f'<div class="genie-says">🧞‍♂️ Genie says: "{text}"</div>', unsafe_allow_html=True)
    
    # Create autoplay container with enhanced autoplay
    st.markdown(f"""
    <div class="autoplay-container" id="container_{unique_id}">
        <div class="audio-status" id="status_{unique_id}">
            🎵 Playing automatically...
        </div>
        
        <!-- Multiple autoplay audio elements for better browser compatibility -->
        <audio id="audio1_{unique_id}" autoplay preload="auto" style="display: none;">
            <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
        </audio>
        
        <audio id="audio2_{unique_id}" autoplay preload="auto" style="display: none;">
            <source src="data:audio/wav;base64,{audio_b64}" type="audio/wav">
        </audio>
        
        <audio id="audio3_{unique_id}" autoplay preload="auto" style="display: none;">
            <source src="data:audio/mpeg;base64,{audio_b64}" type="audio/mpeg">
        </audio>
    </div>
    
    <script>
    (function() {{
        const audio1 = document.getElementById('audio1_{unique_id}');
        const audio2 = document.getElementById('audio2_{unique_id}');
        const audio3 = document.getElementById('audio3_{unique_id}');
        const status = document.getElementById('status_{unique_id}');
        const container = document.getElementById('container_{unique_id}');
        
        let isPlaying = false;
        
        function updateStatus(message, color = '#32CD32') {{
            if (status) {{
                status.innerHTML = message;
                status.style.color = color;
            }}
        }}
        
        function handlePlaySuccess() {{
            if (!isPlaying) {{
                isPlaying = true;
                updateStatus('🎵 ✅ Playing now!', '#32CD32');
                if (container) {{
                    container.style.borderColor = 'rgba(50,205,50,0.8)';
                }}
            }}
        }}
        
        function handlePlayError() {{
            updateStatus('🎵 ⚡ Audio ready!', '#FFA500');
            if (container) {{
                container.style.borderColor = 'rgba(255,165,0,0.6)';
            }}
        }}
        
        function handleAudioEnd() {{
            updateStatus('🎵 ✅ Finished!', '#888');
            if (container) {{
                container.style.borderColor = 'rgba(50,205,50,0.3)';
                setTimeout(() => {{
                    container.style.opacity = '0.8';
                    container.style.transform = 'scale(0.98)';
                    container.style.transition = 'all 0.5s ease';
                }}, 1500);
            }}
        }}
        
        // Try playing with multiple audio elements
        function tryPlay(audio, name) {{
            if (audio) {{
                audio.volume = 0.8;
                
                audio.addEventListener('loadeddata', function() {{
                    const playPromise = audio.play();
                    
                    if (playPromise !== undefined) {{
                        playPromise.then(handlePlaySuccess).catch(() => {{
                            console.log(`Audio ${name} autoplay blocked`);
                        }});
                    }}
                }});
                
                audio.addEventListener('play', handlePlaySuccess);
                audio.addEventListener('ended', handleAudioEnd);
                audio.addEventListener('error', handlePlayError);
            }}
        }}
        
        // Try all audio elements
        tryPlay(audio1, '1');
        tryPlay(audio2, '2');
        tryPlay(audio3, '3');
        
        // Force play attempt after small delay
        setTimeout(() => {{
            if (!isPlaying) {{
                [audio1, audio2, audio3].forEach((audio) => {{
                    if (audio) {{
                        try {{
                            audio.play().then(handlePlaySuccess).catch(() => {{}});
                        }} catch (e) {{}}
                    }}
                }});
            }}
        }}, 100);
        
    }})();
    </script>
    """, unsafe_allow_html=True)

def record_audio():
    """Record audio from microphone"""
    enable_audio()  # Enable audio on interaction
    
    try:
        fs = 16000
        recording = sd.rec(int(RECORD_SECONDS * fs), samplerate=fs, channels=1)
        
        # Show recording indicator with countdown
        progress_placeholder = st.empty()
        for i in range(RECORD_SECONDS):
            progress_placeholder.markdown(
                f'<div class="recording-indicator">🎙️ Recording... {RECORD_SECONDS-i} seconds left</div>', 
                unsafe_allow_html=True
            )
            time.sleep(1)
        
        progress_placeholder.empty()
        sd.wait()
        recording_int16 = (recording * 32767).astype(np.int16)

        # Check audio level
        audio_level = np.abs(recording_int16).mean()
        
        if audio_level < 50:
            st.warning("⚠️ Audio too quiet. Try speaking closer to the microphone.")
            return False

        write(FILENAME, fs, recording_int16)
        st.success("✅ Audio recorded successfully!")
        return True
    except Exception as e:
        st.error(f"❌ Recording failed: {e}")
        return False

def transcribe_audio():
    """Transcribe audio using AssemblyAI"""
    if not ASSEMBLYAI_API_KEY:
        st.error("❌ AssemblyAI API key not found!")
        return ""
    
    headers = {'authorization': ASSEMBLYAI_API_KEY}
    upload_url = 'https://api.assemblyai.com/v2/upload'

    try:
        with st.spinner("🧠 Understanding your speech..."):
            # Upload audio file
            with open(FILENAME, 'rb') as f:
                response = requests.post(upload_url, headers=headers, data=f.read())
            
            if response.status_code != 200:
                st.error(f"❌ Upload failed: {response.status_code}")
                return ""

            audio_url = response.json().get('upload_url')

            # Request transcription
            transcript_request = {
                'audio_url': audio_url,
                'language_detection': True,
                'punctuate': True,
                'format_text': True,
                'dual_channel': False,
                'speaker_labels': False,
                'language_confidence_threshold': 0.5
            }
            
            transcript_response = requests.post(
                'https://api.assemblyai.com/v2/transcript', 
                json=transcript_request, 
                headers=headers
            )
            
            if transcript_response.status_code != 200:
                st.error("❌ Transcription request failed")
                return ""

            transcript_id = transcript_response.json().get('id')
            polling_url = f'https://api.assemblyai.com/v2/transcript/{transcript_id}'

            # Poll for completion
            for attempt in range(40):
                time.sleep(2.5)
                
                polling_response = requests.get(polling_url, headers=headers)
                if polling_response.status_code != 200:
                    continue
                
                result = polling_response.json()
                status = result.get('status', '')
                
                if status == 'completed':
                    text = result.get('text', '').strip()
                    if text:
                        st.success(f"✅ Transcribed: '{text}'")
                        return text
                    else:
                        st.warning("⚠️ No speech detected in audio")
                        return ""
                elif status == 'error':
                    error_msg = result.get('error', 'Unknown error')
                    st.error(f"❌ Transcription error: {error_msg}")
                    return ""
            
            st.error("❌ Transcription timeout")
            return ""
            
    except Exception as e:
        st.error(f"❌ Transcription exception: {e}")
        return ""

def ask_genie(prompt, context=""):
    """Ask Genie using Groq API"""
    if not GROQ_API_KEY:
        st.error("❌ Groq API key not found!")
        return "Sorry, I need my API key to help you!"
    
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        if context:
            messages.append({"role": "assistant", "content": context})
        
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": "llama3-8b-8192",
            "messages": messages,
            "max_tokens": 100,
            "temperature": 0.7,
            "top_p": 0.9,
            "stop": ["Human:", "User:"]
        }
        
        with st.spinner("🤖 Genie is thinking..."):
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions", 
                json=payload, 
                headers=headers,
                timeout=15
            )
        
        if response.status_code != 200:
            st.error(f"❌ Groq API error: {response.status_code}")
            return "Oops! Genie needs a moment to think. Try asking again!"

        result = response.json()
        
        if 'choices' not in result or not result['choices']:
            st.error("❌ No response from Groq")
            return "Hmm, Genie didn't hear that clearly. Can you say it again?"

        answer = result["choices"][0]["message"]["content"].strip()
        
        # Clean up response for children
        answer = answer.replace("I'm an AI", "I'm Genie")
        answer = answer.replace("artificial intelligence", "magic")
        
        return answer
        
    except Exception as e:
        st.error(f"❌ Groq error: {e}")
        return "Genie is having trouble thinking right now. Let's try again!"

def translate_to_local(text, target_lang):
    """Translate using Groq with better prompts for regional languages"""
    if target_lang == "en-in" or not GROQ_API_KEY:
        return text
    
    try:
        language_prompts = {
            "hi": "You are a native Hindi speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Hindi only using proper Devanagari script. NO English words mixed in.",
            "mr": "You are a native Marathi speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Marathi only using proper Devanagari script. NO English words mixed in.",
            "gu": "You are a native Gujarati speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Gujarati only using proper Gujarati script. NO English words mixed in.",
            "ta": "You are a native Tamil speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Tamil only using proper Tamil script. NO English words mixed in.",
            "bn": "You are a native Bengali speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Bengali only using proper Bengali script. NO English words mixed in.",
            "te": "You are a native Telugu speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Telugu only using proper Telugu script. NO English words mixed in.",
            "kn": "You are a native Kannada speaker translating for children aged 6-12. Translate to SIMPLE, NATURAL Kannada only using proper Kannada script. NO English words mixed in."
        }
        
        if target_lang not in language_prompts:
            return text
        
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "llama3-8b-8192",
            "messages": [
                {"role": "system", "content": language_prompts[target_lang]},
                {"role": "user", "content": text}
            ],
            "max_tokens": 60,
            "temperature": 0.05
        }
        
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions", 
            json=payload, 
            headers=headers,
            timeout=15
        )
        
        if response.status_code != 200:
            return text
        
        result = response.json()
        if 'choices' in result and result['choices']:
            translated = result["choices"][0]["message"]["content"].strip()
            lines = translated.split('\n')
            translated = lines[0].strip()
            
            prefixes_to_remove = ['Translation:', 'Output:', 'Hindi:', 'Marathi:', 'Gujarati:', 'Tamil:', 'Bengali:', 'Telugu:', 'Kannada:', 'Answer:', 'Result:']
            for prefix in prefixes_to_remove:
                if translated.startswith(prefix):
                    translated = translated[len(prefix):].strip()
            
            if '(' in translated:
                translated = translated.split('(')[0].strip()
            
            return translated
        else:
            return text
            
    except Exception as e:
        st.error(f"❌ Translation error: {e}")
        return text

def speak_with_autoplay(text, language="en"):
    """Generate TTS and play automatically without any manual controls"""
    try:
        # Generate TTS audio
        with st.spinner("🎵 Generating speech..."):
            tts = gTTS(text=text, lang=language, slow=False)
            audio_buffer = BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            audio_data = audio_buffer.getvalue()
        
        # Use autoplay-only audio
        create_autoplay_audio(audio_data, text)
        
        st.success("✅ Audio is playing automatically!")
        
    except Exception as e:
        st.error(f"❌ TTS Error: {e}")
        
        # Fallback to English if original language failed
        if language != "en":
            try:
                st.warning("🔄 Trying English fallback...")
                speak_with_autoplay(text, "en")
            except:
                st.error("❌ All audio methods failed")

def main():
    # Header
    st.markdown('<h1 class="main-header">🧞‍♂️ SpeakGenie</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Your Magical Voice English Tutor - Autoplay Only</p>', unsafe_allow_html=True)
    
    # Check API keys
    if not ASSEMBLYAI_API_KEY or not GROQ_API_KEY:
        st.error("❌ ERROR: API keys not found!")
        st.info("Please create a .env file with:\nASSEMBLYAI_API_KEY=your_key_here\nGROQ_API_KEY=your_key_here")
        return
    
    # Audio status indicator
    if not st.session_state.audio_enabled:
        st.info("🎵 **Audio will start automatically after your first recording!**")
    else:
        st.success("✅ **Auto-play audio is enabled!**")
    
    # Setup section
    with st.container():
        st.markdown('<div class="status-box">', unsafe_allow_html=True)
        st.subheader("🎯 Setup Your Learning Session")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🌐 Choose Output Language:**")
            language_options = {
                "English (Indian)": "en-in",
                "Hindi (हिंदी)": "hi", 
                "Marathi (मराठी)": "mr",
                "Gujarati (ગુજરાતી)": "gu",
                "Tamil (தமிழ்)": "ta",
                "Bengali (বাংলা)": "bn",
                "Telugu (తెలుగు)": "te",
                "Kannada (ಕನ್ನಡ)": "kn"
            }
            
            selected_lang = st.selectbox("", list(language_options.keys()))
            st.session_state.output_language = language_options[selected_lang]
        
        with col2:
            st.markdown("**🎭 Choose Learning Mode:**")
            mode_options = {
                "Chat Tutor": "chat",
                "Roleplay Practice": "roleplay"
            }
            
            selected_mode = st.selectbox("", list(mode_options.keys()))
            st.session_state.current_mode = mode_options[selected_mode]
        
        # Roleplay scenario selection
        if st.session_state.current_mode == "roleplay":
            st.markdown("**🎪 Choose Roleplay Scenario:**")
            scenario_options = {
                "School (Teacher-Student)": "school",
                "Store (Shopkeeper-Customer)": "store",
                "Home (Parent-Child)": "home"
            }
            
            selected_scenario = st.selectbox("", list(scenario_options.keys()), key="scenario")
            st.session_state.roleplay_scenario = scenario_options[selected_scenario]
            
            # Start roleplay button
            if st.button("🎭 Start Roleplay Session"):
                enable_audio()  # Enable audio
                st.session_state.roleplay_step = 0
                st.session_state.conversation_history = []
                
                first_prompt = ROLEPLAY_SCENARIOS[st.session_state.roleplay_scenario][0]
                
                # Translate if needed
                if st.session_state.output_language != "en-in":
                    first_prompt = translate_to_local(first_prompt, st.session_state.output_language)
                
                # Add to conversation history
                st.session_state.conversation_history.append(("genie", first_prompt))
                
                # Speak the opening with autoplay
                tts_lang_map = {
                    "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                    "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
                }
                tts_lang = tts_lang_map.get(st.session_state.output_language, "en")
                speak_with_autoplay(first_prompt, tts_lang)
                
                st.session_state.roleplay_step = 1
                st.success(f"🎭 {st.session_state.roleplay_scenario.title()} roleplay started!")
                
                return
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Conversation section
    st.subheader("💬 Conversation")
    
    # Display conversation history
    if st.session_state.conversation_history:
        conversation_container = st.container()
        with conversation_container:
            for speaker, message in st.session_state.conversation_history[-6:]:  # Show last 6 messages
                if speaker == "user":
                    st.markdown(f'<div class="user-message">👤 <strong>You:</strong> {message}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="genie-message">🧞‍♂️ <strong>Genie:</strong> {message}</div>', unsafe_allow_html=True)
    
    # Recording section
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("🎤 Start Recording (5 seconds)", key="record_btn", help="Click to start recording your voice"):
            if record_audio():
                user_text = transcribe_audio()
                
                if user_text:
                    # Add user message to history
                    st.session_state.conversation_history.append(("user", user_text))
                    
                    # Check for exit commands
                    if any(word in user_text.lower() for word in ["bye", "goodbye", "stop", "quit", "exit"]):
                        goodbye_msg = "Goodbye! Keep practicing your English. You're doing great!"
                        
                        if st.session_state.output_language != "en-in":
                            goodbye_msg = translate_to_local(goodbye_msg, st.session_state.output_language)
                        
                        st.session_state.conversation_history.append(("genie", goodbye_msg))
                        
                        tts_lang_map = {
                            "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                            "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
                        }
                        tts_lang = tts_lang_map.get(st.session_state.output_language, "en")
                        speak_with_autoplay(goodbye_msg, tts_lang)
                        
                        st.success("👋 Session ended! Thanks for practicing with Genie!")
                        st.balloons()
                        return
                    
                    # Generate response based on mode
                    if st.session_state.current_mode == "roleplay" and st.session_state.roleplay_scenario:
                        if st.session_state.roleplay_step < len(ROLEPLAY_SCENARIOS[st.session_state.roleplay_scenario]):
                            context = f"In {st.session_state.roleplay_scenario} roleplay, continue the conversation naturally."
                            prompt = f"Child said: '{user_text}'. Respond as the {st.session_state.roleplay_scenario} character, then say: {ROLEPLAY_SCENARIOS[st.session_state.roleplay_scenario][st.session_state.roleplay_step]}"
                            response = ask_genie(prompt, context)
                            st.session_state.roleplay_step += 1
                        else:
                            context = f"Continue the {st.session_state.roleplay_scenario} roleplay naturally."
                            prompt = f"Child said: '{user_text}'. Respond as the {st.session_state.roleplay_scenario} character."
                            response = ask_genie(prompt, context)
                    else:
                        response = ask_genie(user_text, st.session_state.conversation_context)
                    
                    # Translate if needed
                    if st.session_state.output_language != "en-in":
                        response = translate_to_local(response, st.session_state.output_language)
                    
                    # Add genie response to history
                    st.session_state.conversation_history.append(("genie", response))
                    
                    # Speak response with autoplay
                    tts_lang_map = {
                        "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                        "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
                    }
                    tts_lang = tts_lang_map.get(st.session_state.output_language, "en")
                    speak_with_autoplay(response, tts_lang)
                    
                    # Update context
                    st.session_state.conversation_context = f"Previous: Child said '{user_text}', I replied '{response}'"
                    
                    # Rerun to show updated conversation
                    st.rerun()
    
    # Additional controls section
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    # Voice test button
    with col1:
        if st.button("🎵 Test Voice", help="Test the audio system"):
            enable_audio()  # Enable audio
            test_message = "Hello! This is Genie testing the audio system. Can you hear me clearly?"
            
            if st.session_state.output_language != "en-in":
                test_message = translate_to_local(test_message, st.session_state.output_language)
            
            tts_lang_map = {
                "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
            }
            tts_lang = tts_lang_map.get(st.session_state.output_language, "en")
            speak_with_autoplay(test_message, tts_lang)
    
    # Clear conversation button
    with col2:
        if st.session_state.conversation_history:
            if st.button("🗑️ Clear Chat", help="Clear the conversation history"):
                st.session_state.conversation_history = []
                st.session_state.conversation_context = ""
                st.session_state.roleplay_step = 0
                st.success("🧹 Conversation cleared!")
                st.rerun()
    
    # Quick start button
    with col3:
        if st.button("🚀 Quick Start Chat", help="Start a quick chat session"):
            enable_audio()  # Enable audio
            welcome_message = "Hi there! I'm Genie, your English tutor. What would you like to learn today?"
            
            if st.session_state.output_language != "en-in":
                welcome_message = translate_to_local(welcome_message, st.session_state.output_language)
            
            st.session_state.conversation_history.append(("genie", welcome_message))
            st.session_state.current_mode = "chat"
            
            tts_lang_map = {
                "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
            }
            tts_lang = tts_lang_map.get(st.session_state.output_language, "en")
            speak_with_autoplay(welcome_message, tts_lang)
            
            st.success("🎉 Chat session started!")
    
    # Enhanced autoplay tips
    if st.session_state.conversation_history or st.session_state.audio_enabled:
        with st.expander("🔧 Autoplay Audio Information"):
            st.markdown("""
            **🎵 Autoplay-Only Audio System:**
            
            ✅ **What's Different:**
            - Audio plays **automatically** without any manual controls
            - No pause, stop, or replay buttons - pure autoplay experience
            - Multiple audio formats for maximum browser compatibility
            - Enhanced autoplay techniques for better success rate
            
            ✅ **How It Works:**
            1. **First Interaction:** Click any button to enable autoplay
            2. **Automatic Speech:** Genie's responses play immediately
            3. **No Interruptions:** Audio completes without manual intervention
            4. **Browser Friendly:** Works on Chrome, Edge, Firefox, Safari
            
            ✅ **Optimized For:**
            - Children's learning experience
            - Hands-free operation
            - Continuous conversation flow
            - Educational environments
            
            **🔧 If Audio Doesn't Play:**
            - Make sure your browser volume is up
            - Check that your browser allows autoplay
            - Try refreshing the page and clicking "Test Voice"
            - Use Chrome or Edge for best compatibility
            - Disable ad blockers temporarily
            
            **🎯 Perfect For:**
            - Classroom settings
            - Home learning
            - Speech practice
            - Interactive storytelling
            """)
    
    # Show current audio status
    if st.session_state.audio_enabled:
        st.markdown("""
        <div style='background: rgba(50,205,50,0.1); border: 1px solid rgba(50,205,50,0.3); 
                    border-radius: 10px; padding: 1rem; margin: 1rem 0; text-align: center;'>
            <strong style='color: #32CD32;'>🎵 Autoplay Audio System Active</strong><br>
            <small style='color: #888;'>Genie will speak automatically after each response</small>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888; padding: 1rem;'>
        🧞‍♂️ SpeakGenie - Autoplay Only Edition<br>
        <small>Making English learning magical with seamless audio • Powered by AssemblyAI, Groq, and Google TTS</small>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()