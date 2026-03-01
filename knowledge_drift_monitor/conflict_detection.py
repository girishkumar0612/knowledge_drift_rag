from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def check_conflict(old_text, new_text):

    prompt = f"""
You are a strict policy comparison system.

Old statement:
{old_text}

New statement:
{new_text}

Do these two statements contradict each other?

Reply strictly in this format:

CONFLICT: YES or NO
REASON: Short explanation.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text