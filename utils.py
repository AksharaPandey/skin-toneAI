import os
from google import genai
from dotenv import load_dotenv

# This tells Python to look in the EXACT folder where this script lives
basedir = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(basedir, ".env"))

api_key = os.getenv("GENAI_API_KEY")

# Safety Check: If the key is missing, this will stop the crash and tell you why
if not api_key:
    raise ValueError("API Key not found! Ensure .env file contains GENAI_API_KEY=your_key")

client = genai.Client(api_key=api_key)

def get_skincare_recommendations(tone, avg_bgr):
    """Sends skin data to Gemini and gets professional advice."""
    
    prompt = f"""
    You are a professional Dermatological Assistant. 
    A user with the following skin data has requested a routine:
    - Detected Tone: {tone}
    - Average BGR Color: {avg_bgr}
    - Study the melanin level based on the tone provided.
    
    Provide a concise 3-step skincare routine (Cleanse, Treat, Protect).
    Focus on ingredients that suit this specific melanin level.
    Keep the tone helpful and professional.
    """
    max_retries=3
    retry_delay=5
    for attempt in range(max_retries):
      try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,  
            config={
                "max_output_tokens": 300,
                "temperature": 0.7
            }
        )
        return response.text.strip()
      except Exception as e:
        if "429" in str(e):
            if attempt < max_retries - 1:
                import time
                time.sleep(retry_delay)
                continue
            else:
               return "⚠️ AI is heavily congested. Please wait 60 seconds and try again."
        return f"Error: {str(e)}"