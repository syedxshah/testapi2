import os
import json
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Study Planner AI Backend")

# ── Helper: Initialize Gemini client (new google.genai SDK) ────────────────
def _get_gemini_client():
    """Returns a configured google.genai client, or None if key is not set."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        return None
    try:
        from google import genai  # New SDK: pip install google-genai
        client = genai.Client(api_key=api_key)
        return client
    except Exception as e:
        print(f"Failed to initialize Gemini client: {e}")
        return None

MODEL = "gemini-2.0-flash"  # Current supported model


# ── Request Models ─────────────────────────────────────────────────────────
class ExplainRequest(BaseModel):
    topic_name: str
    subject: str

class GradeAnswerRequest(BaseModel):
    topic_id: int
    image_path: str
    ocr_text: Optional[str] = None

class GenerateQuestionRequest(BaseModel):
    topic_name: str
    subject: str
    student_class: int
    difficulty: str
    board: str
    excluded_questions: list[str] = []

# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def read_root():
    return {"message": "Study Planner AI Service Running (google-genai SDK)"}

@app.post("/explain")
def explain_topic(req: ExplainRequest):
    client = _get_gemini_client()
    if client:
        try:
            prompt = (
                f"Explain the topic '{req.topic_name}' from Punjab Board Class 9/10 "
                f"{req.subject} syllabus in simple, easy-to-understand bullet points for a student."
            )
            response = client.models.generate_content(model=MODEL, contents=prompt)
            return {"explanation": response.text}
        except Exception as e:
            print(f"Gemini explain error: {e}")

    # Offline fallback
    return {
        "explanation": (
            f"### 📌 Simple Explanation: {req.topic_name} ({req.subject})\n\n"
            f"1. **Core Principle:** {req.topic_name} is a high-frequency topic in Punjab Board exams.\n"
            f"2. **Key Step:** State the exact definition and formula with units.\n"
            f"3. **Board Marking:** Draw labeled diagrams and show step-by-step solutions."
        )
    }


@app.post("/grade_answer")
def grade_answer(req: GradeAnswerRequest):
    client = _get_gemini_client()
    if client:
        try:
            use_vision = not req.ocr_text or req.ocr_text.strip() == ''

            if use_vision and req.image_path and os.path.exists(req.image_path):
                # Feature 5: Desktop — use Gemini Vision to read handwriting directly
                print(f"Feature 5: Vision grading image at {req.image_path}")
                from PIL import Image
                from google.genai import types as genai_types
                img = Image.open(req.image_path)

                prompt = (
                    "You are grading a student's handwritten exam answer.\n"
                    "Look at the image carefully and grade the handwritten answer out of 10.\n"
                    "Provide strict, constructive feedback for a Punjab Board student.\n"
                    "If the image has no written answer (blank or irrelevant), give score 0.\n\n"
                    "Respond ONLY with valid JSON with exactly two keys: "
                    "'score' (number 0-10) and 'feedback' (string). No markdown."
                )
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[prompt, img],
                    config={"response_mime_type": "application/json"}
                )
            else:
                # Text-based grading using extracted OCR text
                prompt = (
                    f"Grade this student's answer out of 10. Provide strict, constructive "
                    f"feedback for a Punjab Board student.\n"
                    f"If the text is empty or irrelevant, give a score of 0.\n\n"
                    f"Topic ID: {req.topic_id}\n"
                    f"Answer text: {req.ocr_text or 'No text provided.'}\n\n"
                    f"Respond ONLY with valid JSON with exactly two keys: "
                    f"'score' (number 0-10) and 'feedback' (string). No markdown."
                )
                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt,
                    config={"response_mime_type": "application/json"}
                )

            response_text = response.text
            try:
                clean = response_text.replace('```json', '').replace('```', '').strip()
                data = json.loads(clean)
                return {
                    "score": float(data.get("score", 0.0)),
                    "feedback": data.get("feedback", response_text),
                    "ocr_text": req.ocr_text or "[Vision graded]"
                }
            except Exception as parse_err:
                print(f"Failed to parse Gemini grade JSON: {parse_err}")
                return {"score": 0.0, "feedback": response_text, "ocr_text": req.ocr_text or ""}

        except Exception as e:
            print(f"Gemini grade_answer error: {e}")

    return {
        "score": 0.0,
        "feedback": "Backend Error: AI grading failed. Check your GEMINI_API_KEY in .env.",
        "ocr_text": req.ocr_text or "Handwritten solution detected."
    }


@app.post("/generate_question")
def generate_question(req: GenerateQuestionRequest):
    """Feature 2: AI-Assisted Question Generation.
    Called when the local past_papers pool is insufficient.
    """
    client = _get_gemini_client()
    if client:
        try:
            excluded_text = ""
            if req.excluded_questions:
                excluded_text = "\n\nDo NOT repeat these already-shown questions:\n" + "\n".join(
                    f"- {q}" for q in req.excluded_questions[:10]
                )

            prompt = (
                f"You are a Punjab Board (Pakistan) Class {req.student_class} {req.subject} exam question generator.\n"
                f"Generate exactly ONE {req.difficulty}-level question for topic: '{req.topic_name}'.\n"
                f"Match the style of real {req.board} past paper questions.\n"
                f"Include: question text, marks, and a model answer.\n"
                f"{excluded_text}\n\n"
                f"Respond ONLY with valid JSON with exactly three keys: "
                f"'question' (string), 'marks' (integer), 'model_answer' (string). No markdown."
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )

            try:
                data = json.loads(response.text.replace('```json', '').replace('```', '').strip())
                return {
                    "question": data.get("question", ""),
                    "marks": data.get("marks", 5),
                    "model_answer": data.get("model_answer", ""),
                    "source": "ai_generated",
                    "board": req.board,
                    "topic_name": req.topic_name,
                }
            except Exception as parse_err:
                print(f"Failed to parse Gemini question JSON: {parse_err}")
        except Exception as e:
            print(f"Gemini generate_question error: {e}")

    # Fallback if API not available
    return {
        "question": f"Explain the concept of {req.topic_name} with reference to {req.board} exam patterns. (5 marks)",
        "marks": 5,
        "model_answer": f"[AI unavailable] Study {req.topic_name} from your {req.subject} textbook.",
        "source": "fallback",
        "board": req.board,
        "topic_name": req.topic_name,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
