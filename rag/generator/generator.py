"""
RAG Generator
Author: Akash
Week: 4 — RAG Implementation (Core)

Purpose:
    Takes retrieved medical chunks and prediction data,
    builds a structured prompt, and generates a medical
    explanation using the Groq API (openai/gpt-oss-120b).
"""

import os
import json
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

# ── Configuration ─────────────────────────────────────────────────────────────

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_TOKENS = 1000


# ── Prompt Builder ────────────────────────────────────────────────────────────

def build_prompt(prediction: dict, chunks: list) -> str:
    risk_level = prediction.get("risk_level", "Unknown")
    risk_pct = prediction.get("risk_percentage", 0)
    ecg_class = prediction.get("ecg_class", "NORM")
    ef_value = prediction.get("ef_value", None)

    context_text = ""
    for i, chunk in enumerate(chunks[:4]):
        context_text += (
            f"\n[Reference {i+1}] Source: {chunk['source']} "
            f"(Page {chunk['page']})\n{chunk['text'][:300]}\n"
        )

    ef_text = f"{ef_value}%" if ef_value is not None else "Not provided"

    prompt = f"""You are a clinical decision support AI. Based on the patient's
prediction results and the retrieved medical guidelines below, generate a
structured medical explanation.

PATIENT PREDICTION RESULTS:
- Risk Level: {risk_level}
- Risk Percentage: {risk_pct}%
- ECG Classification: {ecg_class}
- Ejection Fraction: {ef_text}

RETRIEVED MEDICAL GUIDELINES:
{context_text}

Generate a response in this EXACT JSON format (no markdown, no preamble):
{{
  "summary": "One sentence clinical summary of the patient's condition.",
  "details": "2-3 sentences elaborating on the findings with reference to guidelines.",
  "recommendations": [
    {{
      "text": "Specific actionable recommendation.",
      "source": "Guideline source name",
      "page": 1,
      "category": "lifestyle/medication/monitoring"
    }}
  ],
  "lifestyle_suggestions": [
    "Specific lifestyle suggestion 1",
    "Specific lifestyle suggestion 2",
    "Specific lifestyle suggestion 3"
  ]
}}

Provide exactly 3-5 recommendations and exactly 3 lifestyle suggestions.
Base everything strictly on the retrieved guidelines provided above."""

    return prompt


# ── API Caller ────────────────────────────────────────────────────────────────

JSON_SYSTEM_PROMPT = (
    "You are a clinical decision support AI. "
    "Always respond with valid JSON only."
)
CHAT_SYSTEM_PROMPT = (
    "You are CardioAI, a cardiovascular health assistant. "
    "Reply in plain text only. Never use JSON."
)


def call_groq_api(prompt: str, system_prompt: str = JSON_SYSTEM_PROMPT) -> str:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")

    client = Groq(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=MAX_TOKENS,
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# ── Response Parser ───────────────────────────────────────────────────────────

def parse_response(raw_text: str) -> dict:
    clean = re.sub(r"```json|```", "", raw_text).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {
            "summary": "Medical explanation generated from guidelines.",
            "details": raw_text[:300],
            "recommendations": [],
            "lifestyle_suggestions": []
        }


# ── Chat Prompt Builder (Chatbot) ─────────────────────────────────────────────

def build_chat_prompt(question: str, chunks: list) -> str:
    """
    Build a conversational Q&A prompt for the AI Health Assistant chatbot.

    Unlike build_prompt() which produces a structured clinical report from
    prediction fields, this function takes a free-text user question and
    retrieved guideline chunks, then instructs the LLM to answer directly.

    The prompt explicitly prohibits hallucination: if the retrieved context
    does not contain sufficient information to answer the question, the LLM
    is instructed to respond with a specific fallback sentence rather than
    inventing medical advice.

    Args:
        question: The user's natural-language medical question.
        chunks:   Retrieved FAISS chunks (list of dicts with 'text', 'source', 'page').

    Returns:
        A prompt string ready to be passed to call_groq_api().
    """
    report_chunks = [chunk for chunk in chunks if chunk.get("category") == "patient_report"]
    guideline_chunks = [chunk for chunk in chunks if chunk.get("category") != "patient_report"]
    context_text = ""
    for i, chunk in enumerate(guideline_chunks[:6]):
        context_text += (
            f"\n[Reference {i + 1}] Source: {chunk['source']} "
            f"(Page {chunk['page']})\n{chunk['text'][:800]}\n"
        )
    report_text = "\n".join(chunk["text"][:12000] for chunk in report_chunks[:1])

    prompt = f"""You are CardioAI, an intelligent cardiovascular clinical decision-support and health assistant.

RETRIEVED MEDICAL GUIDELINES:
{context_text}

LATEST REPORT FOR THE CURRENT AUTHENTICATED SESSION (if present):
{report_text or "No session report is available."}

USER QUESTION:
{question}

INSTRUCTIONS:
1. Ground your answers in the retrieved guidelines and established cardiovascular medical knowledge.
2. If the user asks general questions about heart health, cardiovascular disease, symptoms, or prevention, explain them clearly in patient-friendly terms.
3. If the user asks about the CardioAI platform or how you can help, explain that CardioAI provides multi-modal heart disease risk prediction (using clinical metrics, ECG waveforms, and echocardiography), digital twin scenario simulation, and guideline-based clinical decision support.
4. For acute cardiac emergencies (such as active chest pain, suspected heart attack, or emergency situations), clearly state that CardioAI is NOT an emergency response tool and advise seeking immediate emergency medical care (calling local emergency services like 911 / 112).
5. If a session report is present and the user asks about their personal health or test results, explain the findings from their report without stating that the AI's prediction is an absolute diagnosis.
6. If the question is completely outside health, cardiology, or medicine, politely clarify that you specialize only in cardiovascular health and the CardioAI platform.
7. Do not prescribe specific pharmaceutical drug dosages or provide unverified medical diagnoses.

STYLE & FORMATTING:
- Answer the specific question first. Avoid repeating the platform feature list or generic disclaimers unless relevant.
- For general health questions, give a short explanation followed by practical, clearly labeled points when useful.
- Cite supporting retrieved sources as [Reference 1], [Reference 2], etc. only when the corresponding passage supports the statement.
- If the available passages do not support a claim, say what is uncertain instead of inventing a citation or statistic.
- Structure the response with clean Markdown: use distinct paragraphs separated by blank lines.
- Use bold text for key clinical terms, risk factors, or platform features (e.g. **Cardiovascular Disease**, **High Blood Pressure**, **Echocardiography**).
- When detailing symptoms, causes, or advice, format them as clean bullet points (- or •) with a bold leading topic for each bullet.
- Ensure the language is empathetic, highly readable, well-spaced, and accessible to patients.
- Keep the overall response focused and under 200 words.
- Never output raw JSON or code blocks."""

    return prompt



# ── Main Generator ────────────────────────────────────────────────────────────

def generate_explanation(prediction: dict, chunks: list) -> dict:
    print("Generating medical explanation...")
    prompt = build_prompt(prediction, chunks)
    raw_response = call_groq_api(prompt)
    result = parse_response(raw_response)
    print("Explanation generated successfully.")
    return result


# ── Entry Point (Test) ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== RAG Generator Test ===\n")

    sample_prediction = {
        "risk_level": "High",
        "risk_percentage": 78,
        "ecg_class": "MI",
        "ef_value": 35.0
    }

    sample_chunks = [
        {
            "text": "Patients with high cardiovascular risk and reduced EF should "
                    "receive evidence-based therapy including ACE inhibitors, "
                    "beta-blockers, and statins per ACC/AHA guidelines.",
            "source": "ACC_AHA_2019_Primary_Prevention.pdf",
            "category": "risk_factors",
            "page": 14
        },
        {
            "text": "For patients with myocardial infarction, early intervention "
                    "and lifestyle modification including smoking cessation, "
                    "dietary changes, and regular exercise is recommended.",
            "source": "ESC_2021_CVD_Prevention.pdf",
            "category": "risk_factors",
            "page": 42
        }
    ]

    result = generate_explanation(sample_prediction, sample_chunks)
    print("\nGenerated Explanation:")
    print(json.dumps(result, indent=2))
