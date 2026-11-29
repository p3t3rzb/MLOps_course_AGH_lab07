import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sentence-transformers/multi-qa-mpnet-base-cos-v1"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = torch.compile(AutoModel.from_pretrained(MODEL_NAME).eval())


class Request(BaseModel):
    text: str


def embed(text: str) -> list[float]:
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        hidden = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    embedding = (hidden * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(embedding, dim=1)[0].tolist()


embed("warm-up")
app = FastAPI()


@app.post("/embed")
def predict(request: Request) -> dict[str, list[float]]:
    return {"embedding": embed(request.text)}
