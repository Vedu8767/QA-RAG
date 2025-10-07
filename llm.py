import os
from dotenv import load_dotenv
import google.generativeai as genai

# -----------------------------------------------------
# 1️⃣ Load environment variable (.env file)
# -----------------------------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise EnvironmentError("❌ GEMINI_API_KEY not set. Please configure it in your .env file.")

# -----------------------------------------------------
# 2️⃣ Configure Gemini API
# -----------------------------------------------------
genai.configure(api_key=api_key)

# -----------------------------------------------------
# 3️⃣ Gemini call function
# -----------------------------------------------------
def call_gemini(prompt: str, model: str = "gemini-1.5-pro-latest"):
    """
    Calls Gemini model and returns a concise, factual answer.
    Includes error handling for model version or quota issues.
    """
    try:
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"⚠️ Gemini API Error: {str(e)}"

# -----------------------------------------------------
# 4️⃣ Generate answer using context (used in app.py)
# -----------------------------------------------------
def generate_answer_from_context(question, retrieved_docs):
    """
    Generates a concise answer from document chunks using Gemini.
    """
    context = "\n\n".join([doc[0] for doc in retrieved_docs])

    prompt = f"""
You are a precise AI assistant.
Answer ONLY using the given document context.
Give short, factual answers in one or two sentences.
If the answer is missing in the document, reply:
"The document does not mention this."

---
Context:
{context}

---
Question:
{question}

Final Answer:
    """

    return call_gemini(prompt)
