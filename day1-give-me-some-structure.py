import os
import sys
import logging
import argparse
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ValidationError, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class JobPosting(BaseModel):
    """Schema for a job posting."""
    job_title: str = Field(description="The title of the job")
    job_location: str = Field(description="The location of the job")
    job_description: str = Field(description="A brief description of the job responsibilities and requirements")
    salary: str = Field(description="The salary range for the job")

class JobPostingGenerator:
    """Generates job postings using an LLM."""

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        """Initialize the generator with the specified model."""
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.error("GOOGLE_API_KEY not found in environment variables.")
            raise ValueError("GOOGLE_API_KEY is required.")

        try:
            self.llm = ChatGoogleGenerativeAI(model=model_name, api_key=api_key, temperature=0.7)
            self.structured_llm = self.llm.with_structured_output(JobPosting)
            
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful assistant that generates job postings."),
                ("user", "Generate a detailed job posting for: {topic}")
            ])
            
            self.chain = self.prompt | self.structured_llm
            logger.info(f"JobPostingGenerator initialized with model: {model_name}")
        except Exception as e:
            logger.exception("Failed to initialize JobPostingGenerator")
            raise e

    def generate(self, topic: str) -> Optional[JobPosting]:
        """Generates a job posting for a given topic."""
        logger.info(f"🚀 Researching job posting for: {topic}...")
        try:
            # invocations with with_structured_output return the pydantic object directly
            result = self.chain.invoke({"topic": topic})
            
            if not result:
                logger.error("LLM returned empty result.")
                return None

            logger.info("Successfully generated job posting.")
            return result

        except ValidationError as e:
            logger.error(f"Validation error for generated data: {e}")
            return None
        except Exception as e:
            logger.exception(f"An error occurred during generation: {e}")
            return None

def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description="Generate a job posting for a specific topic.")
    parser.add_argument("topic", nargs="?", default="Data Engineer", help="The topic or job title to generate a posting for.")
    
    args = parser.parse_args()
    
    try:
        generator = JobPostingGenerator()
        posting = generator.generate(args.topic)
        
        if posting:
            print("\n--- Generated Job Posting ---")
            print(f"Title:       {posting.job_title}")
            print(f"Location:    {posting.job_location}")
            print(f"Salary:      {posting.salary}")
            print(f"Description: {posting.job_description}")
            print("-----------------------------\n")
        else:
            print("Failed to generate job posting.")
            sys.exit(1)
            
    except ValueError as e:
        print(f"Configuration Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
