
# ==============================================================================
# Script: Groq API and Model Availability Test
# Purpose: Identify available LLMs and test the replacement model
# Date Created: 2026-12-07
# ==============================================================================

import os
from dotenv import load_dotenv
from openai import OpenAI


# ==============================================================================
# 1. API Configuration
# ==============================================================================
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file.")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

MODEL_NAME = "openai/gpt-oss-20b"


# ==============================================================================
# 2. List Available Models
# ==============================================================================
models = client.models.list()
available_models = sorted(model.id for model in models.data)

print("\nAvailable Groq Models:\n")

for model in available_models:
    print(model)

if MODEL_NAME not in available_models:
    raise ValueError(f"{MODEL_NAME} is not available.")

print(f"\nSelected model: {MODEL_NAME}")


# ==============================================================================
# 3. Test Response Generation
# ==============================================================================
response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "system",
            "content": "You are a helpful educational assistant."
        },
        {
            "role": "user",
            "content": "Explain machine learning in simple terms."
        }
    ],
    temperature=0.2,
    max_completion_tokens=1024
)

print("\nModel:", response.model)
print("\nResponse:", response.choices[0].message.content)
print("\nFinish Reason:", response.choices[0].finish_reason)
print("\nToken Usage:", response.usage)
