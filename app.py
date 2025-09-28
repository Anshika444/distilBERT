from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Load DistilBERT sentiment analysis pipeline on CPU
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1  # CPU
)

# Request body model
class TextItem(BaseModel):
    text: str

# POST endpoint for predictions
@app.post("/predict")
def predict(item: TextItem):
    result = classifier(item.text)
    return {"prediction": result}

# Optional: simple GET route to check server
@app.get("/")
def home():
    return {"message": "API is running"}
