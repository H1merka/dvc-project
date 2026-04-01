import sys
import yaml
import json
import os
from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import sys, os
sys.path.append(os.getcwd())
from src.loggers import get_logger

logger = get_logger('EVALUATE')

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def eval_model(config):
    logger.info("Loading test dataset and model")
    test_df = pd.read_csv(config['data']['testset_path'])
    Y_test = test_df['price']
    X_test = test_df.drop('price', axis=1)
    
    model = joblib.load(config['train']['model_path'])
    preds = model.predict(X_test)
    
    import numpy as np
    rmse = np.sqrt(mean_squared_error(Y_test, preds))
    r2 = r2_score(Y_test, preds)
    mae = mean_absolute_error(Y_test, preds)
    
    logger.info(f"Evaluation results - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.2f}")
    
    metrics_path = config['evaluate']['metrics_path']
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump({"rmse": rmse, "r2": r2, "mae": mae}, f, indent=4)
        
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/stages/evaluate.py <config.yaml>")
    config_path = sys.argv[1]
    eval_model(load_config(config_path))
