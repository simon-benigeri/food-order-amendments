import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Access the API key
openai_api_key = os.getenv("OPENAI_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY") 
google_api_key = os.getenv("GOOGLE_API_KEY")
deep_infra_api_key = os.getenv("DEEP_INFRA_API_KEY")

if openai_api_key is not None:
    print("OpenAI API key found in .env file.")
else:
    print("OpenAI API key not found in .env file.")

if anthropic_api_key is not None:
    print("Anthropic API key found in .env file.")
else:
    print("Anthropic API key not found in .env file.")

if google_api_key is not None:
    print("Google API key found in .env file.")
else:
    print("Google API key not found in .env file.")

if deep_infra_api_key is not None:
    print("Deep Infra API key found in .env file.")
else:
    print("Deep Infra API key not found in .env file.")