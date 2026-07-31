import os
import json
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Study Planner AI Backend")

# ── Helper: Initialize Groq client ────────────────
def _get_groq_client():
    """Returns a configured Groq client, or None if key is not set."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "YOUR_GROQ_API_KEY_HERE":
        return None
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        return client
    except Exception as e:
        print(f"Failed to initialize Groq client: {e}")
        return None

MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "llama-3.2-90b-vision-preview"


# ── Request Models ─────────────────────────────────────────────────────────
class SignupRequest(BaseModel):
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class ProfileRequest(BaseModel):
    email: str
    uname: str
    age: int
    phone: str
    gender: str

class UpdateProfileRequest(BaseModel):
    old_email: str
    new_email: str
    password: str
    uname: str
    age: int
    phone: str
    gender: str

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

# ── In-Memory Database (Lost on Restart) ──────────────────────────────────
# users_db maps email -> {"password": "...", "profile": {...}}
users_db = {}

# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def read_root():
    return {"message": "Study Planner AI Service Running"}

@app.post("/signup")
def signup(req: SignupRequest):
    if req.email in users_db:
        return {"success": False, "message": "Email already exists"}
    users_db[req.email] = {"password": req.password, "profile": None}
    return {"success": True, "message": "User created successfully"}

@app.post("/login")
def login(req: LoginRequest):
    user = users_db.get(req.email)
    if user and user["password"] == req.password:
        return {"success": True, "message": "Login successful", "profile": user["profile"]}
    return {"success": False, "message": "Invalid email or password"}

@app.post("/profile")
def setup_profile(req: ProfileRequest):
    if req.email not in users_db:
        return {"success": False, "message": "User not found"}
    users_db[req.email]["profile"] = {
        "uname": req.uname,
        "age": req.age,
        "phone": req.phone,
        "gender": req.gender,
    }
    return {"success": True, "message": "Profile updated successfully"}

@app.post("/update_profile")
def update_profile(req: UpdateProfileRequest):
    if req.old_email not in users_db:
        return {"success": False, "message": "User not found"}
    
    if req.new_email != req.old_email and req.new_email in users_db:
        return {"success": False, "message": "New email already in use"}
    
    user_data = users_db.pop(req.old_email)
    
    user_data["password"] = req.password
    if user_data["profile"] is None:
        user_data["profile"] = {}
        
    user_data["profile"]["uname"] = req.uname
    user_data["profile"]["age"] = req.age
    user_data["profile"]["phone"] = req.phone
    user_data["profile"]["gender"] = req.gender
    
    users_db[req.new_email] = user_data
    
    return {"success": True, "message": "Profile updated successfully"}

@app.post("/explain")
def explain_topic(req: ExplainRequest):
    client = _get_groq_client()
    if client:
        try:
            prompt = (
                f"Explain the topic '{req.topic_name}' from Punjab Board Class 9/10 "
                f"{req.subject} syllabus in simple, easy-to-understand bullet points for a student."
            )
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}]
            )
            return {"explanation": response.choices[0].message.content}
        except Exception as e:
            print(f"Groq explain error: {e}")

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
    client = _get_groq_client()
    if client:
        try:
            use_vision = not req.ocr_text or req.ocr_text.strip() == ''

            if use_vision and req.image_path and os.path.exists(req.image_path):
                # Feature 5: Desktop — use Groq Vision to read handwriting directly
                print(f"Feature 5: Vision grading image at {req.image_path}")
                import base64
                
                with open(req.image_path, "rb") as image_file:
                    base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                    
                prompt = (
                    "You are grading a student's handwritten exam answer.\n"
                    "Look at the image carefully and grade the handwritten answer out of 10.\n"
                    "Provide strict, constructive feedback for a Punjab Board student.\n"
                    "If the image has no written answer (blank or irrelevant), give score 0.\n\n"
                    "Respond ONLY with valid JSON with exactly two keys: "
                    "'score' (number 0-10) and 'feedback' (string). No markdown."
                )
                
                response = client.chat.completions.create(
                    model=VISION_MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}",
                                    },
                                },
                            ],
                        }
                    ],
                    response_format={"type": "json_object"}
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
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}
                )

            response_text = response.choices[0].message.content
            try:
                data = json.loads(response_text)
                return {
                    "score": float(data.get("score", 0.0)),
                    "feedback": data.get("feedback", response_text),
                    "ocr_text": req.ocr_text or "[Vision graded]"
                }
            except Exception as parse_err:
                print(f"Failed to parse Groq grade JSON: {parse_err}")
                return {"score": 0.0, "feedback": response_text, "ocr_text": req.ocr_text or ""}

        except Exception as e:
            print(f"Groq grade_answer error: {e}")

    return {
        "score": 0.0,
        "feedback": "Backend Error: AI grading failed. Check your GROQ_API_KEY in .env.",
        "ocr_text": req.ocr_text or "Handwritten solution detected."
    }


@app.post("/generate_question")
def generate_question(req: GenerateQuestionRequest):
    """Feature 2: AI-Assisted Question Generation.
    Called when the local past_papers pool is insufficient.
    """
    client = _get_groq_client()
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

            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )

            try:
                data = json.loads(response.choices[0].message.content)
                return {
                    "question": data.get("question", ""),
                    "marks": data.get("marks", 5),
                    "model_answer": data.get("model_answer", ""),
                    "source": "ai_generated",
                    "board": req.board,
                    "topic_name": req.topic_name,
                }
            except Exception as parse_err:
                print(f"Failed to parse Groq question JSON: {parse_err}")
        except Exception as e:
            print(f"Groq generate_question error: {e}")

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
