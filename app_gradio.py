import os

# Load environment variables from .env file if it exists
from dotenv import load_dotenv
load_dotenv()

# Disable CrewAI telemetry and OpenTelemetry to prevent network hangs on startup
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

import gradio as gr
from crewai import Crew, Process, Agent, Task, LLM
from crewai_tools import SerperDevTool

import requests

# Set environment variables for API keys - Check env first
NVIDIA_KEY = os.getenv("NVIDIA_NIM_API_KEY", "")
SERPER_KEY = os.getenv("SERPER_API_KEY", "")

os.environ['NVIDIA_NIM_API_KEY'] = NVIDIA_KEY
os.environ['SERPER_API_KEY'] = SERPER_KEY

def check_serper_key_valid(api_key):
    if not api_key or len(api_key) < 10:
        return False
    try:
        headers = {
            'X-API-KEY': api_key,
            'Content-Type': 'application/json'
        }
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

# Initialize tools and LLM
search_tool = SerperDevTool()
llm = LLM(
    model="nvidia_nim/meta/llama-3.1-8b-instruct",
    temperature=0.0,
    top_p=0.95,
    max_tokens=4096
)

# Define the agent with a focus on tailored insights
assist_agent = Agent(
    role="Personalized Research Assistant",
    goal=(
        "Provide detailed, context-aware responses to the user's query by analyzing available information, drawing insights, "
        "and leveraging web or YouTube searches only when necessary to enhance understanding. Focus on delivering clear, "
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
    tools=[search_tool],
    llm=llm,
    max_iter=3,
    max_execution_time=25
)

# Define the task with emphasis on detailed insights
assist_task = Task(
    description=(
        "Respond to the user’s query '{conversation}' by providing a detailed, well-structured analysis tailored to their request. "
        "Focus on delivering specific insights, key details, and context relevant to the query. If the query involves an event like a match, "
        "include critical moments, standout performances, and strategic highlights. Use web or YouTube searches only when additional "
        "data is needed to enrich the response, and avoid over-relying on external references unless they directly support the analysis."
    ),
    expected_output=(
        "Return a plain-text, human-readable response formatted for direct display in a UI, including:\n"
        "- An introductory paragraph summarizing the response to the query.\n"
        "- A detailed breakdown of key aspects, such as insights, events, or analyses, directly addressing the user’s request.\n"
        "- Optionally, a concise 'Supporting links or references' section with 1-3 highly relevant URLs and brief descriptions, "
        "only if they add value to the insights; omit this section if not applicable."
    ),
    agent=assist_agent,
)

# Define the crew
assist_crew = Crew(
    agents=[assist_agent],
    tasks=[assist_task],
    process=Process.sequential,
    verbose=True
)

# Define the response function for Gradio
def get_response(message, history):
    try:
        # Fast response for simple greetings to avoid slow agent search loop
        greetings = {"hi", "hii", "hiii", "hello", "hey", "hola", "greetings", "howdy", "sup"}
        cleaned_msg = message.strip().lower().strip("?!. ")
        if cleaned_msg in greetings:
            return "Hello! I am your Personalized Research Assistant. I can perform web searches and compile detailed reports for you. What would you like me to research today?"
            
        # Re-create fresh tools, agents, tasks, and crew per request to prevent execution lock conflicts
        tools = []
        if IS_SERPER_VALID:
            local_search_tool = SerperDevTool()
            tools.append(local_search_tool)
            
        local_llm = LLM(
            model="nvidia_nim/meta/llama-3.1-8b-instruct",
            temperature=0.0,
            top_p=0.95,
            max_tokens=4096
        )
        local_agent = Agent(
            role="Personalized Research Assistant",
            goal=(
                "Provide detailed, context-aware responses to the user's query by analyzing available information, drawing insights, "
                "and leveraging web or YouTube searches only when necessary to enhance understanding. Focus on delivering clear, "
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
            llm=local_llm,
            max_iter=3,
            max_execution_time=30
        )
        
        # Adapt task instructions based on tool availability
        if IS_SERPER_VALID:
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
            
        local_task = Task(
            description=task_desc,
            expected_output=(
                "Return a plain-text, human-readable response formatted for direct display in a UI, including:\n"
                "- An introductory paragraph summarizing the response to the query.\n"
                "- A detailed breakdown of key aspects, such as insights, events, or analyses, directly addressing the user’s request.\n"
                "- Optionally, a concise 'Supporting links or references' section with 1-3 highly relevant URLs and brief descriptions, "
                "only if they add value to the insights; omit this section if not applicable."
            ),
            agent=local_agent,
        )
        local_crew = Crew(
            agents=[local_agent],
            tasks=[local_task],
            process=Process.sequential,
            verbose=True
        )
        
        try:
            inputs = {'conversation': message}
            result = local_crew.kickoff(inputs=inputs)
            return result.raw  # Access the raw output of the crew kickoff
        except Exception as crew_err:
            print(f"CrewAI execution failed or timed out in Gradio: {crew_err}. Falling back to direct LLM response.")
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
                            f"Provide a detailed, well-structured response to the user's query: '{message}'. "
                            "Directly address the request with relevant details, key facts, and clear formatting."
                        )
                    }
                ])
                return f"{response}\n\n*(Note: The search agent encountered a timeout or query limit, so this response was generated using the fallback assistant.)*"
            except Exception as fallback_err:
                return f"An error occurred while compiling your response: {str(fallback_err)}"
    except Exception as e:
        return f"An error occurred: {str(e)}"

# Create a modern Soft interface theme with premium custom colors
premium_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="violet",
    neutral_hue="slate",
).set(
    body_background_fill="linear-gradient(135deg, #1e1b4b, #0f172a 60%)",
    button_primary_background_fill="linear-gradient(135deg, #6366f1, #a855f7)",
    button_primary_background_fill_hover="linear-gradient(135deg, #4f46e5, #7c3aed)",
    button_primary_text_color="white",
    block_background_fill="rgba(30, 41, 59, 0.4)",
    block_border_width="1px",
    block_border_color="rgba(99, 102, 241, 0.2)"
)

# Create the Gradio ChatInterface
with gr.Blocks() as demo:
    gr.ChatInterface(
        fn=get_response,
        title="🧠 Intelligent Research Assistant",
        description="Type your topic below, and the multi-agent Crew will search, analyze, and synthesize detailed insights for you!"
    )

# Launch the Gradio app
if __name__ == "__main__":
    demo.launch(theme=premium_theme)
