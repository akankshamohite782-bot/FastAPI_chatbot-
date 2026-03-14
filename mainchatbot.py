from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# Create FastAPI app
app = FastAPI(title="Chatbot API")

# Load small open-source LLM (GPT-2)
chatbot = pipeline("text-generation", model="gpt2")

# Define user input structure
class UserMessage(BaseModel):
    message: str

# POST endpoint for chat
@app.post("/chat")
def chat(user_message: UserMessage):
    response = chatbot(user_message.message, max_length=50, do_sample=True)
    return {"response": response[0]["generated_text"]}

# Optional GET endpoint to check server
@app.get("/")
def root():
    return {"message": "Chatbot API is running!"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5022)