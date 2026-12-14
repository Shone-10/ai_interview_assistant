# AI Interview Assistant

A Streamlit web application for practicing mock interviews using your resume, a chosen technical domain, voice or text answers, optional live camera face-detection proctoring, and Groq-powered feedback and reporting.

## Features

- **Resume Parsing & Analysis**: Paste resume text directly or upload a `.pdf`, `.docx`, or `.txt` file. Extracts structured details (`skills`, `experience`, `education`, and `projects`) using Groq (`llama-3.3-70b-versatile`).
- **Tailored Question Generation**: Generates 8 domain-specific questions across **Technical**, **HR**, and **Scenario** categories based on your resume summary and selected domain:
  - Software Development
  - Data Science
  - AI / Machine Learning
  - Web Development
  - Cybersecurity
  - Cloud Computing
  - Networking
- **Text & Voice Answers**: Answer questions sequentially by typing in the text box or recording audio directly in the browser, transcribed via Groq Whisper (`whisper-large-v3`).
- **Live Camera Monitoring (Optional)**: Toggleable webcam feed in the sidebar using WebRTC and OpenCV Haar cascade face detection (`haarcascade_frontalface_default.xml`):
  - Verifies that exactly one face is visible in frame.
  - Shows real-time visual overlays and alerts if no face or multiple faces are detected.
  - Terminates the interview if a single valid face is absent for more than 5 seconds.
- **Automated Evaluation & Report Export**:
  - Batch-analyzes all answers at the end of the session using `llama-3.3-70b-versatile`.
  - Scores each answer from `0` to `10` with feedback, strengths, mistakes, missing points, and an improved sample answer.
  - Displays overall performance metrics (`Good`, `Fair`, `Needs Work`) and lets you download the complete report as a `.txt` file.

## Project Structure

```text
interview/
├── app.py                 # Main Streamlit application
├── scratch/
│   └── test_groq.py       # Quick script to verify GROQ_API_KEY and API connectivity
└── .env                   # Environment variables (GROQ_API_KEY)
```

## Prerequisites

- Python (configured locally with Python 3.14.6 in `venv/`)
- A [Groq API key](https://console.groq.com/)

## Setup & Installation

1. **Create and activate a virtual environment** (if not already using the existing `venv/`):

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   Core dependencies:

   ```powershell
   pip install streamlit groq python-dotenv PyPDF2 docx2txt
   ```

   Optional dependencies for live camera proctoring & face detection:

   ```powershell
   pip install streamlit-webrtc av opencv-python-headless streamlit-autorefresh
   ```

3. **Configure environment variables**:

   Create a `.env` file in the project root with your Groq API key:

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **(Optional) Verify Groq API connectivity**:

   ```powershell
   python scratch/test_groq.py
   ```

## Running the App

Start the Streamlit server from the project root:

```powershell
streamlit run app.py
```

Then open the local URL displayed by Streamlit in your browser.

## Usage Flow

1. **Setup (Sidebar)**: Choose an interview domain and toggle **Enable Live Camera** on or off.
2. **Resume Input**: Paste your resume or upload a `.pdf`, `.docx`, or `.txt` file, then click **Analyze Resume**.
3. **Generate Questions**: Click **Generate Questions** to create 8 tailored questions.
4. **Interview**: Answer each question by typing or recording audio and clicking **Convert Voice to Text**, then advance with **Submit & Next Question** (or **Go Back** to revise earlier answers).
5. **Final Report**: Review overall metrics, expand question-by-question feedback, and click **Download Report (.txt)** to save your results.
