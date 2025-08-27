import json
import openai
import sounddevice as sd
import soundfile as sf
import tempfile
import base64
from PIL import Image
import io
from dotenv import load_dotenv

load_dotenv()
client = openai.Client()    

def get_summary_by_title(title: str) -> str:
    with open("book_summaries.json", "r", encoding="utf-8") as f:
        books = json.load(f)
    for book in books:
        if book["title"].lower() == title.lower():
            return book["summary"]
    return "Rezumat indisponibil."

def get_themes_by_title(title: str) -> str:
    with open("book_summaries.json", "r", encoding="utf-8") as f:
        books = json.load(f)
    for book in books:
        if book["title"].lower() == title.lower():
            return book["themes"]
    return "Teme indisponibile."


def is_inapropriate(user_input: str) -> bool:
    try:
        res = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Ești un asistent care filtrează conținutul inadecvat. Fii strict, noi nu tolerăm conținut nepotrivit. Raspunde doar cu 'da' sau 'nu'."},
                {"role": "user", "content": f"Este următorul text inadecvat sau nepotrivit? {user_input}"}
            ]
        )
        ans = res.choices[0].message.content.strip().lower()
        return ans.startswith("da") or "da" in ans  
    except Exception as e:
        print(f"Error checking inappropriate content: {e}")
        return False

def translate_to_english(text: str) -> str:
    try:
        res = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Tradu orice text primit din română în engleză, fără explicații sau comentarii."},
                {"role": "user", "content": text}
            ],
            temperature=0.0
        )
        return res.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error translating text: {e}")
        return text  
    
def translate_from_english(text: str) -> str:
    try:
        res = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages = [
                {"role": "system", "content": "Tradu orice text primit din engleză în română, fără explicații sau comentarii."},
                {"role": "user", "content": text}
            ]
        )
        
        return res.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error translating text: {e}")
        return text

def text_to_speech_openai(text: str, filename: str = "output.mp3", voice: str = "alloy"):
    try:
        response = openai.audio.speech.create(
            model="tts-1",
            voice=voice,
            input=text
        )
        with open(filename, "wb") as f:
            f.write(response.read())
        return filename
    except Exception as e:
        print(f"❌ Eroare la TTS OpenAI: {e}")
        return None

def record_and_transcribe(duration=5, sample_rate=44100):
    print(f"🎙️ Înregistrare în curs ({duration} secunde)... Vorbește acum.")
    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
        sf.write(tmpfile.name, recording, sample_rate)

        with open(tmpfile.name, "rb") as f:
            transcript = openai.audio.transcriptions.create(
                model="whisper-1",
                file=f
            )
            return transcript.text
        
def generate_image(prompt: str) -> str:
    try:
        response = openai.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1024x1024",
            quality="standard",
            n=1
        )
        return response.data[0].url
    except Exception as e:
        print(f"Eroare la generarea imaginii: {e}")
        return None

