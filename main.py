from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import io
from pipeline import MLPipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline_instance = MLPipeline()

# Mock stats for dashboard
stat_cards = {
    "total_threats": {"value": 245, "trend": "up", "percent": 13.5},
    "defended": {"value": 158, "trend": "down", "percent": 6.1},
    "failed": {"value": 37, "trend": "up", "percent": 1.6},
    "total_users": {"value": 3845, "trend": "up", "percent": 11.9}
}

integrity_score = {"total": 7869, "critical": 2573, "suspicious": 2117, "stable": 3179}

top_threats = [
    {"detection": "Sequential Breach", "level": 70, "ip": "45.248.971.32", "country": "🇨🇳"},
    {"detection": "Global Disruption", "level": 50, "ip": "85.123.917.153", "country": "🇺🇸"},
    {"detection": "Analytical Deduction", "level": 30, "ip": "465.223.91.52", "country": "🇨🇳"}
]

bubble_nodes = [
    {"id": 1, "status": "At Risk", "count": 12, "x": 20, "y": 30, "size": 15},
    {"id": 2, "status": "Breached", "count": 5, "x": 50, "y": 20, "size": 10},
    {"id": 3, "status": "Dormant", "count": 34, "x": 70, "y": 60, "size": 25},
    {"id": 4, "status": "New Detections", "count": 8, "x": 40, "y": 70, "size": 12},
    {"id": 5, "status": "At Risk", "count": 18, "x": 80, "y": 90, "size": 18}
]

class TrainRequest(BaseModel):
    classifier: str
    epochs: int
    learning_rate: float
    num_classes: int
    test_split: int
    data_size: int
    features: list[str]
    train_all: bool = False

@app.post("/upload")
async def upload_data(file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    pipeline_instance.load_data(df)
    return {"message": f"Successfully uploaded {file.filename}", "columns": df.columns.tolist()}

@app.post("/preprocess")
def preprocess():
    summary = pipeline_instance.preprocess()
    return summary

@app.get("/eda")
def eda():
    report = pipeline_instance.get_eda()
    return report

@app.post("/train")
def train_model(config: TrainRequest):
    pipeline_instance.manual_feature_selection(config.features)
    split_info = pipeline_instance.split_data(config.test_split, config.data_size)
    train_config = {
        "classifier": config.classifier,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate
    }

    if config.train_all or config.classifier == 'All':
        metrics = pipeline_instance.train_all(train_config)
        return {"message": "All classifiers trained", "split_info": split_info, "model_metrics": metrics}

    pipeline_instance.train(train_config)
    return {"message": "Training completed", "split_info": split_info}

@app.post("/predict")
def predict():
    results = pipeline_instance.predict_and_evaluate()

    if isinstance(results, dict) and pipeline_instance.target_col:
        labels = results.get('predictions', [])
        actuals = results.get('actuals', [])
        if pipeline_instance.target_col in pipeline_instance.preprocessor.encoders:
            le = pipeline_instance.preprocessor.encoders[pipeline_instance.target_col]
            try:
                results['prediction_labels'] = le.inverse_transform(labels)
                results['actual_labels'] = le.inverse_transform(actuals)
            except Exception:
                pass

    return results

@app.post("/features")
def select_features(req: dict):
    method = req.get("method", "rf")
    k = req.get("k", 10)
    features = pipeline_instance.select_features(method, k)
    return {"selected_features": features}

@app.get("/model/status")
def get_model_status():
    if pipeline_instance.model is None:
        return {"status": "Untrained", "model": None, "integrity": integrity_score}
    return {"status": "Ready", "model": pipeline_instance.current_classifier, "integrity": integrity_score}

@app.get("/threats/top")
def get_top_threats():
    return top_threats

@app.get("/dashboard/stats")
def get_dashboard_stats():
    return stat_cards

@app.get("/deployment/nodes")
def get_nodes():
    return bubble_nodes

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
