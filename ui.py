import streamlit as st
from chatbot import ask_chatbot, get_rag_instance
from rag_engine import RAGEngine
from tools import text_to_speech_openai, record_and_transcribe, generate_image, get_themes_by_title

st.title("Smart Librarian 📚")

voice_mode = st.toggle("🎤 Activează voice mode")

response = None


if not voice_mode:
    user_query = st.text_input("Ce fel de carte cauți?", key="text_input")
    if user_query:
        response = ask_chatbot(user_query)
        st.markdown(response)

else:
    if st.button("🎙️ Înregistrează întrebarea vocal"):
        try:
            question = record_and_transcribe()
            st.success(f"📝 Text recunoscut: {question}")
            response = ask_chatbot(question)
            st.markdown(response)
        except Exception as e:
            st.error(f"⚠️ Eroare la transcriere: {e}")


if response:
    if st.button("🔊 Ascultă recomandarea"):
        audio_file = text_to_speech_openai(response, "recomandare.mp3")
        if audio_file:
            with open(audio_file, "rb") as audio:
                st.audio(audio, format="audio/mp3")

rag = get_rag_instance()




if response and st.button("🖼️ Generează imagine pentru carte"):
    title = rag.search(user_query)  
    themes = get_themes_by_title(title)
    image_prompt = f"A visual scene or concept art inspired by the book '{title}', focused on: {themes}"
    image_url = generate_image(image_prompt)
    if image_url:
        st.image(image_url, caption=f"Imagine generată pentru '{title}'")