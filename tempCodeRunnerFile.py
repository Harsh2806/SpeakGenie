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

# Load environment variables
load_dotenv()

# ==== API KEYS ====
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Validate API keys
if not ASSEMBLYAI_API_KEY or not GROQ_API_KEY:
    print("❌ ERROR: API keys not found!")
    print("Please create a .env file with:")
    print("ASSEMBLYAI_API_KEY=your_key_here")
    print("GROQ_API_KEY=your_key_here")
    exit(1)

# ==== CONFIG ====
RECORD_SECONDS = 5
FILENAME = "user_audio.wav"

# Google TTS Language options with supported codes
TTS_LANGUAGES = {
    "english_indian": "en",        # English (will use default)
    "hindi": "hi",                 # Hindi
    "marathi": "mr",               # Marathi 
    "gujarati": "gu",              # Gujarati
    "tamil": "ta",                 # Tamil
    "bengali": "bn",               # Bengali
    "telugu": "te",                # Telugu
    "kannada": "kn",               # Kannada
    "english_us": "en"             # English (fallback)
}

# ==== SYSTEM PROMPT ====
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

# ==== ROLEPLAY SCENARIOS ====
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

# ==== INITIALIZE PYGAME FOR AUDIO ====
def init_audio():
    """Initialize pygame mixer for audio playback"""
    try:
        pygame.mixer.init()
        return True
    except Exception as e:
        print(f"❌ Could not initialize audio: {e}")
        return False

# ==== RECORD AUDIO ====
def record_audio():
    print("🎙 Speak now...")
    fs = 16000
    recording = sd.rec(int(RECORD_SECONDS * fs), samplerate=fs, channels=1)
    sd.wait()
    recording_int16 = (recording * 32767).astype(np.int16)

    # Check if audio is too quiet (improved detection)
    audio_level = np.abs(recording_int16).mean()
    print(f"📊 Audio level: {audio_level}")
    
    if audio_level < 50:  # Lowered threshold
        print("❌ Audio too quiet or silent. Try speaking closer to the microphone.")
        return False

    write(FILENAME, fs, recording_int16)
    print("✅ Audio recorded successfully")
    return True

# ==== TRANSCRIBE AUDIO ====
def transcribe_audio():
    headers = {'authorization': ASSEMBLYAI_API_KEY}
    upload_url = 'https://api.assemblyai.com/v2/upload'

    try:
        # Upload audio file
        with open(FILENAME, 'rb') as f:
            response = requests.post(upload_url, headers=headers, data=f.read())
        
        if response.status_code != 200:
            print(f"❌ Upload failed: {response.status_code}")
            return ""

        audio_url = response.json().get('upload_url')
        print(f"📤 Audio uploaded successfully")

        # Request transcription with better language handling
        transcript_request = {
            'audio_url': audio_url,
            'language_detection': True,  # Auto-detect language
            'punctuate': True,           # Add punctuation
            'format_text': True,         # Format text properly
            'dual_channel': False,       # Single channel audio
            'speaker_labels': False,     # No speaker labeling needed
            'language_confidence_threshold': 0.5  # Lower threshold for regional languages
        }
        
        transcript_response = requests.post(
            'https://api.assemblyai.com/v2/transcript', 
            json=transcript_request, 
            headers=headers
        )
        
        if transcript_response.status_code != 200:
            print(f"❌ Transcription request failed")
            return ""

        transcript_id = transcript_response.json().get('id')
        polling_url = f'https://api.assemblyai.com/v2/transcript/{transcript_id}'

        # Poll for completion with better error handling
        print("🧠 Transcribing...")
        for attempt in range(40):  # Increased timeout for regional languages
            time.sleep(2.5)  # Slightly longer wait
            
            polling_response = requests.get(polling_url, headers=headers)
            if polling_response.status_code != 200:
                continue
            
            result = polling_response.json()
            status = result.get('status', '')
            
            if status == 'completed':
                text = result.get('text', '').strip()
                confidence = result.get('confidence', 0)
                detected_language = result.get('language_code', 'unknown')
                
                print(f"🌍 Detected language: {detected_language}, Confidence: {confidence:.2f}")
                
                if text:
                    print(f"👧 You said: '{text}'")
                    return text
                else:
                    print("❌ No speech detected in audio")
                    return ""
            elif status == 'error':
                error_msg = result.get('error', 'Unknown error')
                print(f"❌ Transcription error: {error_msg}")
                return ""
        
        print("❌ Transcription timeout")
        return ""
        
    except Exception as e:
        print(f"❌ Transcription exception: {e}")
        return ""

# ==== ASK GENIE (GROQ) ====
def ask_genie(prompt, context=""):
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # Build conversation context
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        if context:
            messages.append({"role": "assistant", "content": context})
        
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": "llama3-8b-8192",  # Confirmed working model
            "messages": messages,
            "max_tokens": 100,  # Shorter for voice responses
            "temperature": 0.7,
            "top_p": 0.9,
            "stop": ["Human:", "User:"]  # Prevent role confusion
        }
        
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions", 
            json=payload, 
            headers=headers,
            timeout=15
        )
        
        if response.status_code != 200:
            print(f"❌ Groq API error: {response.status_code}")
            return "Oops! Genie needs a moment to think. Try asking again!"

        result = response.json()
        
        if 'choices' not in result or not result['choices']:
            print("❌ No response from Groq")
            return "Hmm, Genie didn't hear that clearly. Can you say it again?"

        answer = result["choices"][0]["message"]["content"].strip()
        
        # Clean up response for children
        answer = answer.replace("I'm an AI", "I'm Genie")
        answer = answer.replace("artificial intelligence", "magic")
        
        print(f"🤖 Genie says: {answer}")
        return answer
        
    except Exception as e:
        print(f"❌ Groq error: {e}")
        return "Genie is having trouble thinking right now. Let's try again!"

# ==== IMPROVED TRANSLATION ====
def translate_to_local(text, target_lang):
    """Translate using Groq with better prompts for regional languages"""
    try:
        if target_lang == "hi":
            system_prompt = """You are a native Hindi speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Hindi only
- Use words a child would understand
- Keep the same friendly tone
- Use proper Devanagari script
- NO English words mixed in
- Make it sound like how a Hindi teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "मैं बहुत अच्छा हूँ, पूछने के लिए धन्यवाद!"

Translate this to simple Hindi:"""
        
        elif target_lang == "mr":
            system_prompt = """You are a native Marathi speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Marathi only
- Use words a child would understand  
- Keep the same friendly tone
- Use proper Devanagari script
- NO English words mixed in
- Make it sound like how a Marathi teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "मी खूप बरा आहे, विचारल्याबद्दल धन्यवाद!"

Translate this to simple Marathi:"""

        elif target_lang == "gu":
            system_prompt = """You are a native Gujarati speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Gujarati only
- Use words a child would understand
- Keep the same friendly tone
- Use proper Gujarati script
- NO English words mixed in
- Make it sound like how a Gujarati teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "હું ખૂબ સારો છું, પૂછવા બદલ આભાર!"

Translate this to simple Gujarati:"""

        elif target_lang == "ta":
            system_prompt = """You are a native Tamil speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Tamil only
- Use words a child would understand
- Keep the same friendly tone
- Use proper Tamil script
- NO English words mixed in
- Make it sound like how a Tamil teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "நான் மிகவும் நன்றாக இருக்கிறேன், கேட்டதற்கு நன்றி!"

Translate this to simple Tamil:"""

        elif target_lang == "bn":
            system_prompt = """You are a native Bengali speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Bengali only
- Use words a child would understand
- Keep the same friendly tone
- Use proper Bengali script
- NO English words mixed in
- Make it sound like how a Bengali teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "আমি খুব ভালো আছি, জিজ্ঞেস করার জন্য ধন্যবাদ!"

Translate this to simple Bengali:"""

        elif target_lang == "te":
            system_prompt = """You are a native Telugu speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Telugu only
- Use words a child would understand
- Keep the same friendly tone
- Use proper Telugu script
- NO English words mixed in
- Make it sound like how a Telugu teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "నేను చాలా బాగున్నాను, అడిగినందుకు ధన్యవాదాలు!"

Translate this to simple Telugu:"""

        elif target_lang == "kn":
            system_prompt = """You are a native Kannada speaker translating for children aged 6-12.

RULES:
- Translate to SIMPLE, NATURAL Kannada only
- Use words a child would understand
- Keep the same friendly tone
- Use proper Kannada script
- NO English words mixed in
- Make it sound like how a Kannada teacher would actually speak to a child

Example:
"I'm doing great, thanks for asking!" → "ನಾನು ತುಂಬಾ ಚೆನ್ನಾಗಿದ್ದೇನೆ, ಕೇಳಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು!"

Translate this to simple Kannada:"""
        
        else:
            return text
        
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "llama3-8b-8192",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            "max_tokens": 60,  # Even shorter for cleaner output
            "temperature": 0.05  # Very low for consistent translation
        }
        
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions", 
            json=payload, 
            headers=headers,
            timeout=15
        )
        
        if response.status_code != 200:
            print(f"❌ Translation failed, using English")
            return text
        
        result = response.json()
        if 'choices' in result and result['choices']:
            translated = result["choices"][0]["message"]["content"].strip()
            # Clean up any extra text more aggressively
            lines = translated.split('\n')
            translated = lines[0].strip()  # Take only first line
            
            # Remove common prefixes
            prefixes_to_remove = ['Translation:', 'Output:', 'Hindi:', 'Marathi:', 'Gujarati:', 'Tamil:', 'Bengali:', 'Telugu:', 'Kannada:', 'Answer:', 'Result:']
            for prefix in prefixes_to_remove:
                if translated.startswith(prefix):
                    translated = translated[len(prefix):].strip()
            
            # Remove parentheses and everything inside
            if '(' in translated:
                translated = translated.split('(')[0].strip()
            
            print(f"🌐 Translated to {target_lang}: {translated}")
            return translated
        else:
            return text
            
    except Exception as e:
        print(f"❌ Translation error: {e}")
        return text

# ==== GOOGLE TTS (REPLACEMENT FOR ELEVENLABS) ====
def speak_with_gtts(text, language="en"):
    """Use Google TTS instead of ElevenLabs (free and reliable)"""
    try:
        print(f"🔊 Generating speech in {language}...")
        
        # Create TTS object with faster speech
        tts = gTTS(text=text, lang=language, slow=False)
        
        # Save to BytesIO buffer (memory, not file)
        audio_buffer = BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        # Play using pygame with adjusted playback speed
        pygame.mixer.music.load(audio_buffer)
        pygame.mixer.music.play()
        
        # Wait for playback to finish
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)  # Shorter sleep for more responsive checking
        
        print("✅ Speech completed")
        
    except Exception as e:
        print(f"❌ TTS Error: {e}")
        print("💡 Falling back to English...")
        # Fallback to English if language not supported
        if language != "en":
            try:
                tts = gTTS(text=text, lang="en", slow=False)
                audio_buffer = BytesIO()
                tts.write_to_fp(audio_buffer)
                audio_buffer.seek(0)
                pygame.mixer.music.load(audio_buffer)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
                print("✅ Speech completed (English fallback)")
            except Exception as e2:
                print(f"❌ Fallback TTS also failed: {e2}")
                print("💡 Make sure you have internet connection for Google TTS")

# ==== SMART LANGUAGE DETECTION ====
def detect_output_language(text, user_preference):
    """Determine which language to use for output"""
    
    # If user specified a preference, respect it
    if user_preference in ["hi", "mr", "gu", "ta", "bn", "te", "kn"]:
        return user_preference
    
    # Check for different language scripts
    scripts = {
        "hi": 'अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह',
        "gu": 'અઆઇઈઉઊએઐઓઔકખગઘચછજઝટઠડઢણતથદધનપફબભમયરલવશષસહ',
        "ta": 'அஆஇஈஉஊஎஏஐஒஓஔகஙசஞடணதநபமயரலவழளறன',
        "bn": 'অআইঈউঊএঐওঔকখগঘচছজঝটঠডঢণতথদধনপফবভমযরলশষসহ',
        "te": 'అఆఇఈఉఊఎఏఐఒఓఔకఖగఘచఛజఝటఠడఢణతథదధనపఫబభమయరలవశషసహ',
        "kn": 'ಅಆಇಈಉಊಎಏಐಒಓಔಕಖಗಘಚಛಜಝಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಲವಶಷಸಹ'
    }
    
    for lang, chars in scripts.items():
        if any(char in text for char in chars):
            return lang
    
    # Marathi uses Devanagari like Hindi, so check for Marathi-specific words
    marathi_words = ['आहे', 'आहेत', 'नाही', 'काय', 'कसे', 'कुठे', 'केव्हा']
    if any(word in text for word in marathi_words):
        return "mr"
    
    # Default to Indian English
    return "en-in"

# ==== MAIN CONVERSATION LOOP ====
def main():
    print("🎧 Welcome to SpeakGenie - Your Voice English Tutor!")
    print("🔧 Now using Google TTS (free and reliable!)")
    
    # Initialize audio system
    if not init_audio():
        print("❌ Cannot initialize audio system")
        return
    
    # Get user preferences
    print("\n🌐 Language Options:")
    print("1. English (Indian accent)")
    print("2. Hindi (हिंदी)")
    print("3. Marathi (मराठी)")
    print("4. Gujarati (ગુજરાતી)")
    print("5. Tamil (தமிழ்)")
    print("6. Bengali (বাংলা)")
    print("7. Telugu (తెలుగు)")
    print("8. Kannada (ಕನ್ನಡ)")
    
    lang_choice = input("Choose output language (1-8, Enter for English): ").strip()
    lang_map = {
        "1": "en-in", "2": "hi", "3": "mr", "4": "gu", 
        "5": "ta", "6": "bn", "7": "te", "8": "kn"
    }
    output_lang = lang_map.get(lang_choice, "en-in")
    
    print("\n🎯 Mode Options:")
    print("1. Chat Tutor (ask any English questions)")
    print("2. Roleplay (practice conversations)")
    
    mode = input("Choose mode (1-2): ").strip()
    
    roleplay_scenario = ""
    roleplay_step = 0
    conversation_context = ""
    
    if mode == "2":
        print("\n🎭 Roleplay Scenarios:")
        print("1. School (teacher-student)")
        print("2. Store (shopkeeper-customer)")  
        print("3. Home (parent-child)")
        
        scenario_choice = input("Choose scenario (1-3): ").strip()
        scenario_map = {"1": "school", "2": "store", "3": "home"}
        roleplay_scenario = scenario_map.get(scenario_choice, "school")
        
        print(f"🎭 Starting {roleplay_scenario} roleplay!")
        
        # Start with first roleplay prompt
        first_prompt = ROLEPLAY_SCENARIOS[roleplay_scenario][0]
        print(f"🤖 Genie: {first_prompt}")
        
        # Translate if needed
        if output_lang != "en-in":
            first_prompt = translate_to_local(first_prompt, output_lang)
        
        # Speak the opening with corrected language mapping
        tts_lang_map = {
            "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
            "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
        }
        tts_lang = tts_lang_map.get(output_lang, "en")
        speak_with_gtts(first_prompt, tts_lang)
        roleplay_step = 1
    
    print("\n🎤 Ready! Start speaking...")
    
    conversation_count = 0
    
    while True:
        try:
            print(f"\n--- Turn {conversation_count + 1} ---")
            
            # Record user input
            if not record_audio():
                continue
            
            # Transcribe
            user_text = transcribe_audio()
            if not user_text:
                print("🔄 Didn't catch that. Try speaking a bit louder!")
                continue
            
            # Check for exit commands
            if any(word in user_text.lower() for word in ["bye", "goodbye", "stop", "quit", "exit"]):
                goodbye_msg = "Goodbye! Keep practicing your English. You're doing great!"
                print(f"🤖 Genie: {goodbye_msg}")
                
                if output_lang != "en-in":
                    goodbye_msg = translate_to_local(goodbye_msg, output_lang)
                
                tts_lang_map = {
                    "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                    "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
                }
                tts_lang = tts_lang_map.get(output_lang, "en")
                speak_with_gtts(goodbye_msg, tts_lang)
                break
            
            # Generate response based on mode
            if mode == "2" and roleplay_scenario:
                # Roleplay mode
                if roleplay_step < len(ROLEPLAY_SCENARIOS[roleplay_scenario]):
                    # Use predefined scenario
                    context = f"In {roleplay_scenario} roleplay, continue the conversation naturally."
                    prompt = f"Child said: '{user_text}'. Respond as the {roleplay_scenario} character, then say: {ROLEPLAY_SCENARIOS[roleplay_scenario][roleplay_step]}"
                    response = ask_genie(prompt, context)
                    roleplay_step += 1
                else:
                    # Free-form roleplay after scenario
                    context = f"Continue the {roleplay_scenario} roleplay naturally."
                    prompt = f"Child said: '{user_text}'. Respond as the {roleplay_scenario} character."
                    response = ask_genie(prompt, context)
            else:
                # Chat tutor mode
                response = ask_genie(user_text, conversation_context)
            
            # Translate if needed
            if output_lang != "en-in":
                response = translate_to_local(response, output_lang)
            
            # Speak response with corrected language mapping
            tts_lang_map = {
                "hi": "hi", "mr": "mr", "gu": "gu", "ta": "ta",
                "bn": "bn", "te": "te", "kn": "kn", "en-in": "en"
            }
            tts_lang = tts_lang_map.get(output_lang, "en")
            speak_with_gtts(response, tts_lang)
            
            # Update context for next turn
            conversation_context = f"Previous: Child said '{user_text}', I replied '{response}'"
            conversation_count += 1
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye! Thanks for practicing with Genie!")
            break
        except Exception as e:
            print(f"❌ Error during conversation: {e}")
            print("🔄 Let's try again!")
            continue

if __name__ == "__main__":
    main()