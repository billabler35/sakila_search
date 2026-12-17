import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from pymongo import MongoClient

# Load MONGO_URI and HF_TOKEN from your .env file
load_dotenv()

# 1. Test MongoDB Atlas Connection
mongo_client = MongoClient(os.getenv("MONGO_URI"))
mongo_client.admin.command("ping")
print("1. MongoDB Atlas: Connected!")

# 2. Test Hugging Face Cloud Inference (Text Generation)
hf_client = InferenceClient(token=os.getenv("HF_TOKEN"))
response = hf_client.chat_completion(
    model="meta-llama/Llama-3.2-3B-Instruct",
    messages=[{"role": "user", "content": "Say hello in 5 words or less."}],
    max_tokens=20
)
ai_reply = response.choices[0].message.content.strip()
print(f"2. Hugging Face AI: {ai_reply}")

# 3. Save the AI's response to MongoDB Atlas
db = mongo_client["ai_playground"]
result = db["test_logs"].insert_one({
    "prompt": "Say hello in 5 words or less.",
    "response": ai_reply
})
print(f"3. Saved to Atlas! Document ID: {result.inserted_id}")

