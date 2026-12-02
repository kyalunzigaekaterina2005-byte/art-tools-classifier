import os
import secrets
from contextlib import asynccontextmanager
import torch
import torch.nn as nn
from torchvision import models
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import RequestValidationError
from src.preprocessing import preprocess_image_bytes
load_dotenv(override=True)

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pt")
API_USER = os.getenv("API_USER", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "secret123")
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 5 * 1024 * 1024))

ml_artifacts = {}
security = HTTPBasic()

def build_model(num_classes: int):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.path.exists(MODEL_PATH):
        try:
            checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            classes = checkpoint["classes"]
            model = build_model(len(classes))
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            ml_artifacts["model"] = model
            ml_artifacts["classes"] = classes
            ml_artifacts["img_size"] = checkpoint.get("img_size", 224)
            print("Модель успешно загружена!")
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
    else:
        print(f"Файл модели не найден по пути: {MODEL_PATH}")
    yield
    ml_artifacts.clear()

app = FastAPI(title="Art Tools Classifier API", lifespan=lifespan)

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "code": exc.status_code})

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "Ошибка валидации параметров", "code": 422})

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "Внутренняя ошибка сервера", "code": 500})

def verify_auth(credentials: HTTPBasicCredentials = Depends(security)):
    is_user_ok = secrets.compare_digest(credentials.username, API_USER)
    is_pass_ok = secrets.compare_digest(credentials.password, API_PASSWORD)
    if not (is_user_ok and is_pass_ok):
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")
    return credentials.username

def check_model_ready():
    if "model" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="Модель не загружена или не готова")

@app.get("/info")
def get_info():
    check_model_ready()
    return {
        "classes": ml_artifacts["classes"],
        "input_shape": [1, 3, ml_artifacts["img_size"], ml_artifacts["img_size"]],
        "model": "ResNet18"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), user: str = Depends(verify_auth)):
    check_model_ready()
    
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Передан пустой файл")
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"Размер файла превышает лимит ({MAX_FILE_SIZE} байт)")

    try:
        tensor = preprocess_image_bytes(contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    with torch.no_grad():
        logits = ml_artifacts["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0]

    classes = ml_artifacts["classes"]
    top_probs, top_idxs = torch.topk(probs, k=len(classes))
    
    top_k = [
        {"class": classes[idx.item()], "confidence": round(prob.item(), 4)}
        for prob, idx in zip(top_probs, top_idxs)
    ]

    return {
        "prediction": top_k[0]["class"],
        "confidence": top_k[0]["confidence"],
        "top_k": top_k
    }