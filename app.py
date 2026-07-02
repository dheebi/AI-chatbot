import os
import time

# Load environment variables from .env file if it exists
from dotenv import load_dotenv
load_dotenv()

# Disable CrewAI telemetry and OpenTelemetry to prevent network hangs on startup
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

import streamlit as st

# Configure page metadata and layout
st.set_page_config(
    page_title="Intelligent Research Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

import requests

# API Keys Configuration - Check environment/dotenv file
NVIDIA_KEY = os.getenv("NVIDIA_NIM_API_KEY", "")
SERPER_KEY = os.getenv("SERPER_API_KEY", "")

os.environ['NVIDIA_NIM_API_KEY'] = NVIDIA_KEY
os.environ['SERPER_API_KEY'] = SERPER_KEY

@st.cache_data(ttl=3600)
def check_serper_key_valid(api_key):
    if not api_key or len(api_key) < 10:
        return False
    try:
        headers = {
            'X-API-KEY': api_key,
            'Content-Type': 'application/json'
        }
        # Lightweight query to verify API authorization
        response = requests.post(
            'https://google.serper.dev/search',
            headers=headers,
            json={'q': 'ping'},
            timeout=5
        )
        if response.status_code == 200:
            return True
    except Exception:
        pass
    return False

IS_SERPER_VALID = check_serper_key_valid(SERPER_KEY)

from crewai import Crew, Process, Agent, Task, LLM
from crewai_tools import SerperDevTool

# Safe speech recognition import
HAS_SPEECH = False
SPEECH_ERROR_MSG = ""
try:
    import speech_recognition as sr
    import pyaudio
    HAS_SPEECH = True
except ImportError as e:
    SPEECH_ERROR_MSG = str(e)

# Capture live audio from the microphone with safe try-except wrappers
def capture_live_audio(max_retries=3):
    if not HAS_SPEECH:
        return f"Speech recognition dependencies are not available: {SPEECH_ERROR_MSG}"
    
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    
    try:
        # Check if microphones exist
        mics = sr.Microphone.list_microphone_names()
        if not mics:
            return "No microphone devices found on this system. Please plug in a microphone."
    except Exception as e:
        return f"Could not list audio input devices: {str(e)}"

    for attempt in range(max_retries):
        try:
            with sr.Microphone() as source:
                st.info("Adjusting for ambient noise... Please wait.")
                recognizer.adjust_for_ambient_noise(source, duration=1)
                st.info("Listening... Speak now!")
                start_time = time.time()
                audio = recognizer.record(source, duration=10)
                elapsed_time = time.time() - start_time
                st.info(f"Recorded for {elapsed_time:.2f} seconds. Processing transcription...")
                text = recognizer.recognize_google(audio, language="en-US")
                return text
        except sr.UnknownValueError:
            return "Sorry, I could not understand the audio. Please try speaking closer to the microphone."
        except sr.RequestError as e:
            st.warning(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}. Retrying...")
            if attempt == max_retries - 1:
                return f"Speech recognition service error: {str(e)}. Check your internet connection."
            time.sleep(2)
        except Exception as e:
            return f"Error recording audio: {str(e)}"

# Setup CrewAI components (instantiated per request to prevent concurrent executor conflicts)
def get_crew(search_enabled=True):
    llm = LLM(
        model="nvidia_nim/meta/llama-3.1-8b-instruct",
        temperature=0.0,
        top_p=0.95,
        max_tokens=4096
    )
    tools = []
    if search_enabled:
        search_tool = SerperDevTool()
        tools.append(search_tool)
        
    assist_agent = Agent(
        role="Personalized Research Assistant",
        goal=(
            "Provide detailed, context-aware responses to the user's query by analyzing available information, drawing insights, "
            "and leveraging web searches only when necessary to enhance understanding. Focus on delivering clear, "
            "actionable, and comprehensive answers tailored to the user’s specific request, prioritizing depth over generic outputs."
        ),
        backstory=(
            "Built as a highly adaptive and insightful assistant, you excel at interpreting user queries, synthesizing information, "
            "and providing thorough analyses. Whether the task requires breaking down complex events, offering strategic insights, "
            "or fetching supplementary resources, your aim is to meet the user’s needs with precision and clarity, avoiding unnecessary filler. "
            "CRITICAL: You MUST use tools when needed. When calling a tool, you MUST use the exact format:\n"
            "Thought: [your reasoning]\n"
            "Action: [tool name]\n"
            "Action Input: [JSON arguments, e.g. {\"search_query\": \"...\"}]\n"
            "Do not wrap the thought, action, or action input in a json code block."
        ),
        verbose=True,
        allow_delegation=False,
        tools=tools,
        llm=llm,
        max_iter=3,
        max_execution_time=30
    )
    
    # Adapt task instructions based on tool availability
    if search_enabled:
        task_desc = (
            "Respond to the user’s query '{conversation}' by providing a detailed, well-structured analysis tailored to their request. "
            "Focus on delivering specific insights, key details, and context relevant to the query. If the query involves an event like a match, "
            "include critical moments, standout performances, and strategic highlights. Use web searches only when additional "
            "data is needed to enrich the response, and avoid over-relying on external references unless they directly support the analysis."
        )
    else:
        task_desc = (
            "Respond to the user’s query '{conversation}' by providing a detailed, well-structured analysis tailored to their request. "
            "Focus on delivering specific insights, key details, and context relevant to the query. If the query involves an event like a match, "
            "include critical moments, standout performances, and strategic highlights. Rely strictly on your internal knowledge base to "
            "answer the user query, and write a thorough, context-aware response without attempting to perform external web searches."
        )
        
    assist_task = Task(
        description=task_desc,
        expected_output=(
            "Return a plain-text, human-readable response formatted for direct display in a UI, including:\n"
            "- An introductory paragraph summarizing the response to the query.\n"
            "- A detailed breakdown of key aspects, such as insights, events, or analyses, directly addressing the user’s request.\n"
            "- Optionally, a concise 'Supporting links or references' section with 1-3 highly relevant URLs and brief descriptions, "
            "only if they add value to the insights; omit this section if not applicable."
        ),
        agent=assist_agent,
    )
    assist_crew = Crew(
        agents=[assist_agent],
        tasks=[assist_task],
        process=Process.sequential,
        verbose=True
    )
    return assist_crew

def run_crew_with_fallback(user_message, search_enabled):
    try:
        crew = get_crew(search_enabled=search_enabled)
        inputs = {'conversation': user_message}
        result = crew.kickoff(inputs=inputs).raw
        return result
    except Exception as e:
        print(f"CrewAI execution failed or timed out: {e}. Falling back to direct LLM response.")
        try:
            fallback_llm = LLM(
                model="nvidia_nim/meta/llama-3.1-8b-instruct",
                temperature=0.0,
                top_p=0.95,
                max_tokens=4096
            )
            response = fallback_llm.call([
                {
                    "role": "user",
                    "content": (
                        f"Provide a detailed, well-structured response to the user's query: '{user_message}'. "
                        "Directly address the request with relevant details, key facts, and clear formatting."
                    )
                }
            ])
            return f"{response}\n\n*(Note: The search agent encountered a timeout or query limit, so this response was generated using the fallback assistant.)*"
        except Exception as fallback_err:
            return f"An error occurred while compiling your response: {str(fallback_err)}"

def main():
    # Premium CSS for high-end styling, gradients, and custom responsive layouts
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        /* Apply fonts and background styles */
        * {
            font-family: 'Outfit', sans-serif;
        }
        
        .stApp {
            background: radial-gradient(circle at top right, #1e1b4b, #0f172a 60%);
            color: #f8fafc;
        }
        
        /* Headers styling */
        .main-title {
            font-size: 3.2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
            letter-spacing: -0.025em;
        }
        
        .subheader {
            font-size: 1.2rem;
            color: #94a3b8;
            text-align: center;
            margin-bottom: 2.5rem;
            font-weight: 300;
        }
        
        /* Style for glassmorphic cards representing messages */
        .chat-bubble-user {
            background-color: rgba(99, 102, 241, 0.15);
            border-left: 5px solid #6366f1;
            padding: 1rem 1.5rem;
            border-radius: 12px;
            margin: 0.8rem 0;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1);
            animation: fadeIn 0.4s ease-out;
        }
        
        .chat-bubble-assistant {
            background-color: rgba(30, 41, 59, 0.5);
            border-left: 5px solid #a855f7;
            padding: 1rem 1.5rem;
            border-radius: 12px;
            margin: 0.8rem 0;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1);
            animation: fadeIn 0.4s ease-out;
        }
        
        .chat-role-label {
            font-weight: 600;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.4rem;
        }
        
        .chat-role-user {
            color: #818cf8;
        }
        
        .chat-role-assistant {
            color: #c084fc;
        }
        
        /* Voice Button customization */
        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #4f46e5, #7c3aed);
            color: white;
            font-weight: 600;
            border: none;
            border-radius: 8px;
            padding: 0.6rem 1.2rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
        }
        
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5);
            background: linear-gradient(135deg, #5850ec, #8946f2);
        }
        
        .stButton>button:active {
            transform: translateY(0);
        }
        
        /* Keyframe animations */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        </style>
    """, unsafe_allow_html=True)

    # Main Title and Subtitle
    st.markdown('<div class="main-title">Personalized Research Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader">Harnessing advanced agents to synthesize facts via text or voice.</div>', unsafe_allow_html=True)

    # Sidebar documentation and settings
    with st.sidebar:
        st.markdown("### 🧠 Assistant Settings")
        st.write("Configured with **Llama-3.1-8B-Instruct** running via NVIDIA NIM.")
        
        # NVIDIA NIM API Key check
        if not NVIDIA_KEY:
            st.error("🔑 NVIDIA NIM API Key is missing! Please configure `NVIDIA_NIM_API_KEY` in your `.env` file.")
        
        # Audio status check
        if HAS_SPEECH:
            st.success("🎤 Voice recognition is active!")
        else:
            st.warning("⚠️ Voice features are disabled.")
            st.info(f"Reason: PyAudio/SpeechRecognition dependencies are missing. Install using the workshop commands.")
            
        # Serper API status check
        if IS_SERPER_VALID:
            st.success("🔍 Web search is active!")
        else:
            st.warning("⚠️ Web search is disabled.")
            st.info("Reason: Serper API key is invalid/unauthorized (403). The assistant will rely on its internal knowledge base instead of web searching.")
            
        st.markdown("---")
        st.markdown("### 🤖 About the Assistant")
        st.write("This application deploys a CrewAI agent designed to search, analyze, and synthesize deep insights. You can type your request or click the voice button in the main panel.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages with premium custom bubbles
    for idx, message in enumerate(st.session_state.messages):
        role = message["role"]
        content = message["content"]
        
        if role == "user":
            st.markdown(
                f'<div class="chat-bubble-user"><div class="chat-role-label chat-role-user">👤 You</div><div>{content}</div></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="chat-bubble-assistant"><div class="chat-role-label chat-role-assistant">🤖 Research Assistant</div><div>{content}</div></div>',
                unsafe_allow_html=True
            )

    # Display welcome message if empty
    if not st.session_state.messages:
        st.markdown(
            '<div class="chat-bubble-assistant"><div class="chat-role-label chat-role-assistant">🤖 Research Assistant</div><div>Hello! I am your Personalized Research Assistant. Ask me anything via text below, or activate your microphone to search by voice.</div></div>',
            unsafe_allow_html=True
        )

    # Main layout partition for inputs
    col_input, col_voice = st.columns([4, 1])

    # Text input
    with col_input:
        prompt = st.chat_input("Type your request here...")

    # Voice Input
    with col_voice:
        voice_btn = st.button("🎤 Use Voice", disabled=not HAS_SPEECH, help="Speak for up to 10 seconds to submit a query")

    # Processing logic for Voice input
    if voice_btn and HAS_SPEECH:
        with st.spinner("Capturing live audio..."):
            text = capture_live_audio(max_retries=3)
            
        if text and not text.startswith("Sorry") and not text.startswith("Failed") and not text.startswith("Error") and not text.startswith("Speech"):
            st.session_state.messages.append({"role": "user", "content": text})
            st.markdown(
                f'<div class="chat-bubble-user"><div class="chat-role-label chat-role-user">👤 You</div><div>{text}</div></div>',
                unsafe_allow_html=True
            )
            
            # Fast response for simple greetings to avoid slow agent search loop
            greetings = {"hi", "hii", "hiii", "hello", "hey", "hola", "greetings", "howdy", "sup"}
            cleaned_text = text.strip().lower().strip("?!. ")
            if cleaned_text in greetings:
                result = "Hello! I am your Personalized Research Assistant. I can perform web searches and compile detailed reports for you. What would you like me to research today?"
            else:
                with st.spinner("Agent compiling research findings..."):
                    result = run_crew_with_fallback(text, search_enabled=IS_SERPER_VALID)
                
            st.session_state.messages.append({"role": "assistant", "content": result})
            st.rerun()
        else:
            st.error(text)

    # Processing logic for Text input
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.rerun()

    # Rerun logic to process the last added user message
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        user_message = st.session_state.messages[-1]["content"]
        
        # Fast response for simple greetings to avoid slow agent search loop
        greetings = {"hi", "hii", "hiii", "hello", "hey", "hola", "greetings", "howdy", "sup"}
        cleaned_msg = user_message.strip().lower().strip("?!. ")
        if cleaned_msg in greetings:
            result = "Hello! I am your Personalized Research Assistant. I can perform web searches and compile detailed reports for you. What would you like me to research today?"
        else:
            with st.spinner("Agent compiling research findings..."):
                result = run_crew_with_fallback(user_message, search_enabled=IS_SERPER_VALID)
            
        st.session_state.messages.append({"role": "assistant", "content": result})
        st.rerun()

if __name__ == "__main__":
    main()
