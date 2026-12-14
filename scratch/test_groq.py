import os
import traceback
from dotenv import load_dotenv
from groq import Groq

try:
    load_dotenv()
    print("API Key loaded:", os.getenv("GROQ_API_KEY")[:10] if os.getenv("GROQ_API_KEY") else "None")
    client = Groq()
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print("Success! Response:", completion.choices[0].message.content)
except Exception as e:
    print("Error occurred:")
    traceback.print_exc()
