# ---------------------------------------------
# Imports
# ---------------------------------------------
from langchain_community.document_loaders import YoutubeLoader
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langdetect import detect
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
import os
import time


# ---------------------------------------------
# Config
# ---------------------------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TRANSLATION = False  # Set to True to enable explicit translation via deep-translator

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found! Did you create a .env file with GROQ_API_KEY=your_key_here?"
    )
elif not GROQ_API_KEY.startswith("gsk_"):
    print("Warning: Your API key does not start with 'gsk_'. It might be invalid.")


# ---------------------------------------------
# Translation Helper
# ---------------------------------------------
def translate(text: str) -> str:
    """Split text into chunks and translate each to English via Google Translate."""
    chunk_size = 4500  # safely under the 5000 char API limit
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    translated_chunks = []

    for i, chunk in enumerate(chunks):
        print(f"  Translating chunk {i + 1}/{len(chunks)}...")
        max_retries = 3
        for attempt in range(max_retries):
            try:
                translated_chunk = GoogleTranslator(source='auto', target='en').translate(chunk)
                translated_chunks.append(translated_chunk)
                time.sleep(1)  # small delay to avoid rate-limiting
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"  Attempt {attempt + 1} failed, retrying in 3s... ({e})")
                    time.sleep(3)
                else:
                    raise Exception(f"Translation failed after {max_retries} attempts: {e}")

    return " ".join(translated_chunks)


# ---------------------------------------------
# Main
# ---------------------------------------------
try:
    # LLM setup
    groq = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0.7,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    gemini= ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Input
    yt_input = input("Enter YouTube URL: ")

    # Load transcript
    loader = YoutubeLoader.from_youtube_url(
        yt_input,
        add_video_info=False,
        language=["en", "hi"],  # try English first, fallback to Hindi
    )
    docs = loader.load()
    print("\n[DEBUG] Transcript fetched successfully.")

    # Combine all doc chunks into one string
    full_text = " ".join([doc.page_content for doc in docs])

    # Language detection
    lang = detect(full_text)
    print(f"[DEBUG] Language detected : {lang}")
    print(f"[DEBUG] Translation       : {'ON' if TRANSLATION else 'OFF'}")

    # Translate if needed
    final_text = full_text
    if lang != 'en' and TRANSLATION:
        print("[DEBUG] Non-English transcript detected. Translating to English...")
        final_text = translate(full_text)
    elif lang != 'en' and not TRANSLATION:
        print("[DEBUG] Non-English transcript detected but TRANSLATION is OFF. Sending as-is.")

    print(f"\n[DEBUG] Length of fetched Transcript: {len(final_text)}")
    print("\n[DEBUG] Final text preview (first 500 chars):")
    print(final_text[:500], "...\n")

    # LLM prompt
    # prompt = f"""You are an expert video content analyst. Summarize the given YouTube transcript in detail:{final_text}"""
    prompt=f""" I am preparing for backend interview , so below is the transcript from a yt video, please explain me every heading and subheading 
                in detail return beautiful HTML of explanation (so that i can copy ,paste it and learn in separate page): {final_text} """  

    response = gemini.invoke(prompt)

    print("\n------------------------------------------- Response -------------------------------------------")
    print(response.content)
    print("-------------------------------------------------------------------------------------------------\n")

except Exception as e:
    print(f"An error occurred: {e}")