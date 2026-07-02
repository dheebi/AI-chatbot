# 🧠 Personalized Research Assistant

An AI-powered agentic search and research assistant built with **CrewAI**, **Streamlit**, and **Gradio**, leveraging the high-speed **Llama-3.1-8B-Instruct** model running via **NVIDIA NIM** and **Serper Dev** for search retrieval.

This assistant is designed to handle queries by combining local reasoning and real-time web searches to construct deep, tailored research summaries.

---

## ✨ Features

- **Multi-Agent Orchestration**: Deploys a dedicated CrewAI agent with custom goals, backstories, and execution constraints.
- **Dual UI Implementations**:
  - **Streamlit App**: Clean, glassmorphic UI, voice recording input support, and configuration diagnostics sidebar.
  - **Gradio App**: Soft, modern interface ideal for standard chat interfaces.
- **Robust Failure Resilience**: Built-in direct LLM fallback to handle search agent timeouts or connection limits gracefully without application crashes.
- **Voice Capabilities**: Record live voice queries for automated transcription and processing (requires audio dependencies).

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd AI-chatbot
```

### 2. Set Up a Virtual Environment
```bash
python -m venv myenv
# Activate on Windows:
myenv\Scripts\activate
# Activate on macOS/Linux:
source myenv/bin/activate
```

### 3. Install Dependencies
Make sure you have all required packages installed in your environment:
```bash
pip install -r requirements.txt
```
*(If you are using voice features, make sure `pyaudio` and `SpeechRecognition` are installed).*

### 4. Configure Environment Variables
1. Copy the `.env.example` file to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and fill in your keys:
   - **`NVIDIA_NIM_API_KEY`**: Obtain from [NVIDIA Build](https://build.nvidia.com/).
   - **`SERPER_API_KEY`**: Obtain from [Serper.dev](https://serper.dev/) for Google Search integration.

---

## 🏃 Running the Application

### Option A: Streamlit UI (Recommended)
Launch the Streamlit app with full sidebar diagnostics and voice capabilities:
```bash
streamlit run app.py
```

### Option B: Gradio Chat Interface
Launch the Gradio interface:
```bash
python app_gradio.py
```

---

## 🔒 Security Note

The `.env` file contains your private API keys and is excluded from Git via `.gitignore`. **Do not upload your `.env` file containing actual keys to public repositories.**
