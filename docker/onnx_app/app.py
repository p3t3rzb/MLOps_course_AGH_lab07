import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer.json")
tokenizer.enable_truncation(512)

options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
options.intra_op_num_threads = 4
session = ort.InferenceSession("model_optimized.onnx", sess_options=options, providers=["CPUExecutionProvider"])


class Request(BaseModel):
    text: str


def embed(text: str) -> list[float]:
    encoding = tokenizer.encode(text)
    input_ids = np.array([encoding.ids], dtype=np.int64)
    attention_mask = np.array([encoding.attention_mask], dtype=np.int64)
    hidden = session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0]
    mask = attention_mask[..., None]
    embedding = (hidden * mask).sum(1) / mask.sum(1)
    return (embedding / np.linalg.norm(embedding, axis=1, keepdims=True))[0].tolist()


app = FastAPI()


@app.post("/embed")
def predict(request: Request) -> dict[str, list[float]]:
    return {"embedding": embed(request.text)}
