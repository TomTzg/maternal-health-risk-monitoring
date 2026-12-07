"""Serve the fitted maternal health risk classifier over HTTP."""

from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from src.models.predict import predict_with_model
from src.utils.utilities import ARTIFACTS, ROOT


WEB = ROOT / "src" / "web"


class RiskInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [
                {
                    "Age": 25,
                    "SystolicBP": 120,
                    "DiastolicBP": 80,
                    "BS": 6.5,
                    "BodyTemp": 98.6,
                    "HeartRate": 80,
                }
            ]
        },
    )

    Age: FiniteFloat = Field(description="Age in years")
    SystolicBP: FiniteFloat = Field(description="Systolic blood pressure in mmHg")
    DiastolicBP: FiniteFloat = Field(description="Diastolic blood pressure in mmHg")
    BS: FiniteFloat = Field(description="Glucose on the dataset's original scale. Its unit is unresolved.")
    BodyTemp: FiniteFloat = Field(description="Body temperature in degrees Fahrenheit")
    HeartRate: FiniteFloat = Field(description="Heart rate in beats per minute")


class RiskPrediction(BaseModel):
    PredictedRisk: Literal["low risk", "mid risk", "high risk"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = ARTIFACTS / "best_model.joblib"
    if not model_path.is_file():
        raise RuntimeError("Missing artifacts/best_model.joblib. Run the training stage first.")
    app.state.model = joblib.load(model_path)
    yield


app = FastAPI(
    title="Maternal Health Risk Classification",
    description="Predict risk labels for a course research demonstration. Clinical use requires independent validation.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    # Keep invalid inputs out of error bodies, including values JSON cannot represent.
    errors = [
        {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict_risk(measurements: RiskInput, request: Request) -> RiskPrediction:
    frame = pd.DataFrame([measurements.model_dump()])
    result = predict_with_model(frame, request.app.state.model)
    return RiskPrediction(PredictedRisk=result["PredictedRisk"].iat[0])
