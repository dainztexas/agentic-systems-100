import os
import sys
import logging
import sqlite3
from typing import Optional
from contextlib import closing

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

def run_chat_with_persistence():
    """Runs a chat session with persistent state using SQLite."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY not found in environment variables.")
        return

    try:
        # Use contextlib.closing to ensure connection is closed
        with closing(sqlite3.connect("history.db", check_same_thread=False)) as conn:
            memory = SqliteSaver(conn)
            
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)
            agent = create_react_agent(llm, tools=[], checkpointer=memory)
            
            config = {"configurable": {"thread_id": "user_session_1"}}
            
            print("--- AI Chatbot Started (Type 'quit' to exit) ---")
            
            while True:
                try:
                    user_input = input("You: ")
                    if user_input.lower() in ['quit', 'exit']:
                        logger.info("Exiting chat session.")
                        break
                    
                    inputs = {"messages": [HumanMessage(content=user_input)]}
                    
                    last_message_content = ""
                    for event in agent.stream(inputs, config=config, stream_mode="values"):
                         last_message = event["messages"][-1]
                         last_message_content = last_message.content

                    print(f"AI: {last_message_content}\n")
                    
                except KeyboardInterrupt:
                    print("\n")
                    logger.info("User interrupted session.")
                    break
                except Exception as e:
                     logger.error(f"An error occurred during chat: {e}")

    except Exception as e:
        logger.exception("Failed to initialize chat agent.")

if __name__ == "__main__":
    run_chat_with_persistence()