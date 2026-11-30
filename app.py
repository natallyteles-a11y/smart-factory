from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "modelo_smart_factory.joblib"
modelo = joblib.load(MODEL_PATH)
app = FastAPI(title="Smart Factory API")

class DadosMaquina(BaseModel):
    tipo: str = Field(pattern="^[HLM]$")
    ar: float
    proc: float
    rot: float
    torque: float
    desg: float

@app.get("/")
def inicio():
    return FileResponse(BASE / "index.html")

@app.get("/health")
def health():
    return {"status": "ok", "modelo_carregado": True}

@app.post("/predict")
def prever(dados: DadosMaquina):
    valores = {
        "Air temperature [K]": dados.ar,
        "Process temperature [K]": dados.proc,
        "Rotational speed [rpm]": dados.rot,
        "Torque [Nm]": dados.torque,
        "Tool wear [min]": dados.desg,
        "Type_H": int(dados.tipo == "H"),
        "Type_L": int(dados.tipo == "L"),
        "Type_M": int(dados.tipo == "M"),
    }
    colunas = list(modelo.feature_names_in_)
    entrada = pd.DataFrame([valores], columns=colunas)
    probabilidades = modelo.predict_proba(entrada)[0]
    classes = list(modelo.classes_)
    prob = float(probabilidades[classes.index(1)])
    previsao = int(modelo.predict(entrada)[0])
    return {"falha": previsao, "probabilidade": round(prob * 100, 2),
            "status": "Possível falha detectada" if previsao == 1 else "Sem falha detectada"}
