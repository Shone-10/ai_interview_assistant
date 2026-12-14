import streamlit as st
import os
import json
import threading
import docx2txt
import PyPDF2
import time
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv

# ── OpenCV (optional) ─────────────────────────────────────────────────────────
try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# ── WebRTC live camera (optional) ─────────────────────────────────────────────
try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    import av
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

# ── Auto-refresh for live face-detection polling ──────────────────────────────
try:
    from streamlit_autorefresh import st_autorefresh
    AUTOREFRESH_AVAILABLE = True
except ImportError:
    AUTOREFRESH_AVAILABLE = False

# ── Load env / Groq ───────────────────────────────────────────────────────────
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(page_title="AI Interview Assistant", page_icon="🎤", layout="wide")

DOMAINS = [
    "Software Development",
    "Data Science",
    "AI / Machine Learning",
    "Web Development",
    "Cybersecurity",
    "Cloud Computing",
    "Networking",
]

# ── Session State Init ────────────────────────────────────────────────────────
_defaults = {
    "questions": [],
    "report": [],
    "voice_transcription": "",
    "current_q_index": 0,
    "collected_answers": {},
    "interview_finished": False,
    "face_alert_shown": False,
    "last_face_time": None,
    "interview_terminated": False,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═════════════════════════════ HELPER FUNCTIONS ═══════════════════════════════

def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def extract_text_from_docx(file):
    with open("temp_resume.docx", "wb") as f:
        f.write(file.read())
    text = docx2txt.process("temp_resume.docx")
    os.remove("temp_resume.docx")
    return text


def extract_resume_text(uploaded_file):
    if uploaded_file is None:
        return ""
    fname = uploaded_file.name.lower()
    try:
        if fname.endswith(".pdf"):
            return extract_text_from_pdf(uploaded_file)
        elif fname.endswith(".docx"):
            return extract_text_from_docx(uploaded_file)
        elif fname.endswith(".txt"):
            return uploaded_file.read().decode("utf-8")
        else:
            st.error("Only PDF, DOCX, and TXT files are supported.")
            return ""
    except Exception as e:
        st.error(f"Resume extraction failed: {e}")
        return ""


def groq_json(prompt: str, schema: dict = None):
    """Call Groq and parse JSON response."""
    try:
        if schema:
            prompt = (
                f"{prompt}\n\nYour response MUST be a valid JSON object strictly "
                f"matching this schema:\n{json.dumps(schema, indent=2)}"
            )
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise JSON generator. Always respond with valid "
                        "JSON only. No explanations, no extra text."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        return json.loads(completion.choices[0].message.content)
    except Exception as e:
        st.error(f"Groq API Error: {e}")
        return {}


def analyze_resume(resume_text):
    schema = {
        "type": "object",
        "properties": {
            "skills": {"type": "array", "items": {"type": "string"}},
            "experience": {"type": "string"},
            "education": {"type": "string"},
            "projects": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["skills", "experience", "education", "projects"],
    }
    return groq_json(f"Extract resume details as JSON.\n\nResume:\n{resume_text}", schema)


def generate_questions(domain, resume_summary):
    schema = {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["Technical", "HR", "Scenario"]},
                        "question": {"type": "string"},
                    },
                    "required": ["type", "question"],
                },
            }
        },
        "required": ["questions"],
    }
    prompt = (
        f"Generate 8 interview questions for a candidate.\n"
        f"Domain: {domain}\n"
        f"Resume summary:\n{json.dumps(resume_summary, indent=2)}\n"
        f"Include a mix of Technical, HR, and Scenario-based questions.\n"
        f"Return only valid JSON matching the schema."
    )
    data = groq_json(prompt, schema)
    return data.get("questions", [])


def transcribe_audio(audio_file):
    """
    Transcribe audio using Groq Whisper directly from the in-memory bytes.
    """
    import io
    import traceback
    try:
        audio_file.seek(0)
        audio_bytes = audio_file.read()
        
        # Get filename and MIME type from Streamlit's UploadedFile object
        mime_type = getattr(audio_file, "type", "audio/wav") or "audio/wav"
        
        # Map MIME type to correct extension for Groq format detection
        ext = ".wav"
        if "webm" in mime_type:
            ext = ".webm"
        elif "ogg" in mime_type:
            ext = ".ogg"
        elif "mp4" in mime_type or "m4a" in mime_type:
            ext = ".mp4"
        elif "mpeg" in mime_type or "mp3" in mime_type:
            ext = ".mp3"
            
        filename = f"audio{ext}"
        bio = io.BytesIO(audio_bytes)

        transcription = groq_client.audio.transcriptions.create(
            file=(filename, bio, mime_type),
            model="whisper-large-v3",
        )
        return transcription.text
    except Exception as e:
        traceback.print_exc()
        st.error(f"Voice transcription failed: {e}")
        return ""


def transcribe_callback(audio_key, text_key):
    audio_file = st.session_state.get(audio_key)
    if audio_file is not None:
        result = transcribe_audio(audio_file)
        if result:
            st.session_state.voice_transcription = result
            st.session_state[text_key] = result
            if "transcription_error" in st.session_state:
                del st.session_state["transcription_error"]
        else:
            st.session_state.transcription_error = "Transcription returned empty. Check your microphone and try again."


# ── Face cascade (cached once) ────────────────────────────────────────────────
@st.cache_resource
def get_face_cascade():
    if not CV2_AVAILABLE:
        return None
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    return None if cascade.empty() else cascade


# ── Live camera VideoProcessor ────────────────────────────────────────────────
if WEBRTC_AVAILABLE and CV2_AVAILABLE:

    class FaceDetectionProcessor(VideoProcessorBase):
        """
        Runs Haar-cascade face detection on every incoming video frame.
        Ensures exactly one face is detected. Multiple faces or no faces trigger warnings.
        Thread-safe `face_status` attribute is polled by the Streamlit UI.
        """

        def __init__(self):
            self.face_status = "ok"          # optimistic default
            self._lock = threading.Lock()

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            cascade = get_face_cascade()

            if cascade is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )

                num_faces = len(faces)
                with self._lock:
                    if num_faces == 1:
                        self.face_status = "ok"
                    elif num_faces == 0:
                        self.face_status = "no_face"
                    else:
                        self.face_status = "multiple_faces"

                if num_faces == 1:
                    (x, y, w, h) = faces[0]
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 0), 2)
                    cv2.putText(
                        img, "Face OK", (x, max(y - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2,
                    )
                elif num_faces > 1:
                    h_img, w_img = img.shape[:2]
                    # Red border for warning
                    cv2.rectangle(img, (0, 0), (w_img - 1, h_img - 1), (0, 0, 220), 6)
                    for (x, y, w, h) in faces:
                        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 220), 2)
                    cv2.putText(
                        img, "MULTIPLE PERSONS DETECTED", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 220), 2,
                    )
                else:
                    h_img, w_img = img.shape[:2]
                    # Red border
                    cv2.rectangle(img, (0, 0), (w_img - 1, h_img - 1), (0, 0, 220), 6)
                    cv2.putText(
                        img, "NO FACE DETECTED", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 220), 2,
                    )

            return av.VideoFrame.from_ndarray(img, format="bgr24")


def analyze_answer(question, answer, domain):
    schema = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 0, "maximum": 10},
            "strengths": {"type": "array", "items": {"type": "string"}},
            "mistakes": {"type": "array", "items": {"type": "string"}},
            "missing_points": {"type": "array", "items": {"type": "string"}},
            "improved_answer": {"type": "string"},
            "feedback": {"type": "string"},
        },
        "required": ["score", "strengths", "mistakes", "missing_points",
                     "improved_answer", "feedback"],
    }
    prompt = (
        f"Analyze this interview answer.\n"
        f"Domain: {domain}\nQuestion: {question}\nCandidate Answer: {answer}\n"
        f"Score 0-10 on relevance, technical accuracy, clarity, completeness, confidence.\n"
        f"Return only valid JSON matching the schema."
    )
    return groq_json(prompt, schema)


def create_report():
    items = st.session_state.report
    count = len(items)
    avg = round(sum(i["analysis"].get("score", 0) for i in items) / count, 2) if count else 0

    lines = [
        "AI INTERVIEW REPORT",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Total Questions Answered: {count}",
        f"Average Score: {avg}/10",
        "",
    ]
    for i, item in enumerate(items, 1):
        a = item["analysis"]
        lines += [
            f"Question {i}",
            f"Type: {item['type']}",
            f"Question: {item['question']}",
            "",
            f"Candidate Answer:\n{item['answer']}",
            "",
            f"Score: {a.get('score', 0)}/10",
            f"Feedback:\n{a.get('feedback', '')}",
            f"Strengths: {', '.join(a.get('strengths', []))}",
            f"Mistakes: {', '.join(a.get('mistakes', []))}",
            f"Missing Points: {', '.join(a.get('missing_points', []))}",
            f"Improved Sample Answer:\n{a.get('improved_answer', '')}",
            "",
            "----------------------------------------",
        ]
    return "\n".join(lines)


# ═════════════════════════════════ UI ════════════════════════════════════════

st.title("🎤 AI Interview Assistance App")
st.caption("Practice interviews using your resume, selected domain, and Groq-powered feedback.")

# ── Termination Screen ────────────────────────────────────────────────────────
if st.session_state.get("interview_terminated"):
    st.error("🚨 **Interview Terminated**")
    st.warning(
        "The interview has been terminated because a valid face was not detected in front of the camera for more than 5 seconds. "
        "Please ensure you are in a well-lit room, directly facing the camera, and that no other people are in the frame."
    )
    if st.button("🔄 Restart Interview", type="primary"):
        for key in [
            "questions", "report", "collected_answers", "current_q_index",
            "interview_finished", "voice_transcription", "interview_terminated",
            "face_alert_shown", "_last_q_idx", "resume_summary", "last_face_time"
        ]:
            st.session_state.pop(key, None)
        st.rerun()
    st.stop()

with st.sidebar:
    st.header("⚙️ Setup")
    domain = st.selectbox("Select interview domain", DOMAINS)
    st.divider()
    st.header("🎥 Settings")
    enable_camera = st.checkbox("Enable Live Camera", value=True)


# ── Step 1: Resume ─────────────────────────────────────────────────────────────
st.header("1. Resume Input")
resume_text_input = st.text_area("Paste your resume text", height=180)
uploaded_resume = st.file_uploader("Or upload resume", type=["pdf", "docx", "txt"])

uploaded_text = extract_resume_text(uploaded_resume)
resume_text = resume_text_input.strip() or uploaded_text.strip()

if st.button("Analyze Resume"):
    if not resume_text:
        st.warning("Please paste or upload your resume.")
    else:
        with st.spinner("Analyzing resume with Groq..."):
            st.session_state.resume_summary = analyze_resume(resume_text)
        st.success("Resume analyzed successfully.")

if "resume_summary" in st.session_state:
    st.subheader("Extracted Resume Details")
    st.json(st.session_state.resume_summary)


# ── Step 2: Generate Questions ─────────────────────────────────────────────────
st.header("2. Generate Interview Questions")

if st.button("Generate Questions"):
    if "resume_summary" not in st.session_state:
        st.warning("Please analyze your resume first.")
    else:
        with st.spinner("Generating questions with Groq..."):
            st.session_state.questions = generate_questions(
                domain, st.session_state.resume_summary
            )
        # Reset interview state
        st.session_state.current_q_index = 0
        st.session_state.collected_answers = {}
        st.session_state.voice_transcription = ""
        st.session_state.report = []
        st.session_state.interview_finished = False
        st.session_state.face_alert_shown = False
        st.session_state.pop("_last_q_idx", None)
        st.success(
            f"✅ {len(st.session_state.questions)} questions generated. "
            "Scroll down to start the interview!"
        )


# ── Step 3: Sequential Interview Flow ─────────────────────────────────────────
if st.session_state.questions and not st.session_state.interview_finished:

    questions = st.session_state.questions
    total = len(questions)
    idx = st.session_state.current_q_index

    st.header("3. Interview — Answer Questions")
    st.progress(idx / total, text=f"Question {idx + 1} of {total}")

    current_question = questions[idx]

    # Sync voice transcription when question changes
    if st.session_state.get("_last_q_idx") != idx:
        st.session_state.voice_transcription = (
            st.session_state.collected_answers.get(idx, {}).get("text", "")
        )
        st.session_state[f"answer_text_{idx}"] = st.session_state.voice_transcription
        st.session_state["_last_q_idx"] = idx
        st.session_state.face_alert_shown = False

    # ── Layout ──────────────────────────────────────────────────────────────
    col1, col2 = (st.columns([3, 2]) if enable_camera else (st.container(), None))

    with col1:
        badge = {"Technical": "🔵 Technical", "HR": "🟢 HR", "Scenario": "🟠 Scenario"}.get(
            current_question["type"], f"⚪ {current_question['type']}"
        )
        st.markdown(f"**{badge}**")
        st.info(current_question["question"])

        typed_answer = st.text_area(
            "Your answer",
            value=st.session_state.voice_transcription,
            height=200,
            key=f"answer_text_{idx}",
            placeholder="Type your answer here, or record your voice below…",
        )

        # ── Voice to Text ────────────────────────────────────────────────────
        st.subheader("🎙️ Voice Answer")
        audio = st.audio_input("Record your answer", key=f"audio_{idx}")
        
        if st.session_state.get("transcription_error"):
            st.error(st.session_state.transcription_error)

        if audio is not None:
            st.button(
                "Convert Voice to Text", 
                key=f"transcribe_{idx}",
                on_click=transcribe_callback,
                args=(f"audio_{idx}", f"answer_text_{idx}")
            )

    # ── Live Camera with Face Detection ──────────────────────────────────────
    if enable_camera and col2 is not None:
        with col2:
            st.subheader("📷 Live Camera")

            if not WEBRTC_AVAILABLE:
                st.warning(
                    "⚠️ `streamlit-webrtc` is not installed.\n"
                    "Run: `pip install streamlit-webrtc av`"
                )
            elif not CV2_AVAILABLE:
                st.warning(
                    "⚠️ `opencv-python` is not installed.\n"
                    "Run: `pip install opencv-python`"
                )
            else:
                # Auto-refresh every 2 s to poll face detection status
                if AUTOREFRESH_AVAILABLE:
                    st_autorefresh(interval=2000, key="face_refresh")

                ctx = webrtc_streamer(
                    key="live_camera",
                    video_processor_factory=FaceDetectionProcessor,
                    rtc_configuration=RTCConfiguration(
                        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
                    ),
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )

                # Poll face detection state and show popup if invalid
                if ctx.video_processor:
                    with ctx.video_processor._lock:
                        status = ctx.video_processor.face_status

                    if "last_face_time" not in st.session_state or st.session_state.last_face_time is None:
                        st.session_state.last_face_time = time.time()

                    if status != "ok":
                        elapsed = time.time() - st.session_state.last_face_time
                        if elapsed > 5.0:
                            st.session_state.interview_terminated = True
                            st.rerun()

                        warn_msg = "⚠️ Face not detected! Please look at the camera." if status == "no_face" else "🚨 Multiple faces detected! Only one person allowed."
                        st.toast(warn_msg, icon="🚨")
                        st.error(f"{warn_msg} (Terminating in {max(0, int(5 - elapsed))}s...)")

                        # Sliding JS banner (appears in the parent Streamlit page)
                        banner_text = "🚨&nbsp; Face Not Detected — Please look directly at the camera!" if status == "no_face" else "🚨&nbsp; Multiple Faces Detected — Only one person allowed!"
                        banner_html = """
                            <script>
                            (function () {
                                var doc  = window.parent.document;
                                var body = doc.body;
                                if (doc.getElementById('face-warn-banner')) return;

                                var style = doc.createElement('style');
                                style.textContent = `
                                    @keyframes slideDown {
                                        from { transform: translateY(-80px); opacity: 0; }
                                        to   { transform: translateY(0);     opacity: 1; }
                                    }
                                    @keyframes fadeOut {
                                        from { opacity: 1; }
                                        to   { opacity: 0; }
                                    }
                                    #face-warn-banner {
                                        position: fixed;
                                        top: 0; left: 0; right: 0;
                                        background: #cc0000;
                                        color: #fff;
                                        text-align: center;
                                        padding: 14px 20px;
                                        font-size: 18px;
                                        font-weight: 700;
                                        z-index: 999999;
                                        animation: slideDown 0.35s ease forwards;
                                        box-shadow: 0 4px 16px rgba(0,0,0,0.4);
                                        letter-spacing: 0.5px;
                                    }
                                `;
                                doc.head.appendChild(style);

                                var banner = doc.createElement('div');
                                banner.id = 'face-warn-banner';
                                banner.innerHTML = '__TEXT__';
                                body.appendChild(banner);

                                setTimeout(function () {
                                    banner.style.animation = 'fadeOut 0.5s ease forwards';
                                    setTimeout(function () {
                                        banner.remove();
                                        style.remove();
                                    }, 520);
                                }, 3500);
                            })();
                            </script>
                        """.replace("__TEXT__", banner_text)

                        st.components.v1.html(banner_html, height=0)
                    else:
                        st.session_state.last_face_time = time.time()
                        st.success("✅ Face detected — you're on camera!")


    # ── Submit / Back ────────────────────────────────────────────────────────
    st.divider()
    is_last = idx == total - 1
    btn_label = "✅ Submit & Finish Interview" if is_last else "➡️ Submit & Next Question"

    b1, b2 = st.columns([2, 1])
    with b1:
        if st.button(btn_label, type="primary", use_container_width=True):
            final = typed_answer.strip()
            if not final:
                st.warning("Please provide an answer before continuing.")
            else:
                st.session_state.collected_answers[idx] = {"text": final}
                st.session_state.voice_transcription = ""
                if is_last:
                    st.session_state.interview_finished = True
                else:
                    st.session_state.current_q_index += 1
                st.rerun()

    with b2:
        if idx > 0 and st.button("⬅️ Go Back", use_container_width=True):
            st.session_state.current_q_index -= 1
            st.rerun()


# ── Step 4: Batch Analysis & Report ───────────────────────────────────────────
elif st.session_state.interview_finished:

    questions = st.session_state.questions
    answers = st.session_state.collected_answers

    if not st.session_state.report:
        st.header("⏳ Analyzing Your Answers…")
        st.info("Please wait while Groq analyzes all your answers.")

        pb = st.progress(0, text="Starting analysis…")
        total = len(questions)

        for i, q in enumerate(questions):
            pb.progress((i + 1) / total, text=f"Analyzing answer {i + 1} of {total}…")
            data = answers.get(i, {})
            text = data.get("text", "")

            analysis = (
                analyze_answer(q["question"], text, domain)
                if text
                else {
                    "score": 0,
                    "strengths": [],
                    "mistakes": ["No answer provided"],
                    "missing_points": [],
                    "improved_answer": "",
                    "feedback": "No answer was given for this question.",
                }
            )
            st.session_state.report.append(
                {
                    "type": q["type"],
                    "question": q["question"],
                    "answer": text,
                    "analysis": analysis,
                }
            )

        pb.progress(1.0, text="✅ Analysis complete!")
        st.rerun()

    # ── Report Display ────────────────────────────────────────────────────────
    st.header("4. 📊 Final Interview Report")

    report = st.session_state.report
    total = len(report)
    avg = round(sum(i["analysis"].get("score", 0) for i in report) / total, 2) if total else 0
    perf = "🟢 Good" if avg >= 7 else "🟡 Fair" if avg >= 4 else "🔴 Needs Work"

    c1, c2, c3 = st.columns(3)
    c1.metric("Questions Answered", total)
    c2.metric("Average Score", f"{avg}/10")
    c3.metric("Performance", perf)

    st.divider()
    st.subheader("📋 Question-by-Question Breakdown")

    for i, item in enumerate(report, 1):
        a = item["analysis"]
        score = a.get("score", 0)
        icon = "🟢" if score >= 7 else "🟡" if score >= 4 else "🔴"
        preview = item["question"][:80] + ("…" if len(item["question"]) > 80 else "")

        with st.expander(
            f"{icon} Q{i} [{item['type']}] — {preview}  |  Score: {score}/10",
            expanded=False,
        ):
            st.markdown(f"**Question:** {item['question']}")
            st.markdown(f"**Score:** {icon} **{score}/10**")
            st.markdown(f"**Your Answer:** {item['answer'] or '_No answer provided_'}")
            st.markdown(f"**💬 Feedback:** {a.get('feedback', '')}")

            cs, cm = st.columns(2)
            with cs:
                st.markdown("**✅ Strengths:**")
                for s in a.get("strengths", []):
                    st.markdown(f"- {s}")
            with cm:
                st.markdown("**❌ Mistakes / Missing:**")
                for m in a.get("mistakes", []):
                    st.markdown(f"- {m}")
                for mp in a.get("missing_points", []):
                    st.markdown(f"- *(missing)* {mp}")

            if a.get("improved_answer"):
                st.markdown("**💡 Improved Sample Answer:**")
                st.info(a["improved_answer"])

    st.divider()
    dc, rc = st.columns([2, 1])
    with dc:
        st.download_button(
            "⬇️ Download Report (.txt)",
            data=create_report(),
            file_name=f"interview_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with rc:
        if st.button("🔄 Restart Interview", use_container_width=True):
            for key in [
                "questions", "report", "collected_answers", "current_q_index",
                "interview_finished", "voice_transcription",
                "face_alert_shown", "_last_q_idx", "resume_summary",
            ]:
                st.session_state.pop(key, None)
            st.rerun()
            