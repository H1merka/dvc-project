import sys
import yaml
import pandas as pd
import joblib
from catboost import CatBoostRegressor
import sys, os
sys.path.append(os.getcwd())
from src.loggers import get_logger

logger = get_logger('TRAIN')

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_model(config):
    logger.info("Loading training dataset")
    train_df = pd.read_csv(config['data']['trainset_path'])
    
    Y = train_df['price']
    X = train_df.drop('price', axis=1)
    
    # Identify categorical columns for CatBoost
    cat_features = X.select_dtypes(include=['object']).columns.tolist()
    
    logger.info(f"Training CatBoost using features: {X.columns}")
    model = CatBoostRegressor(**config['train']['catboost_params'])
    model.fit(X, Y, cat_features=cat_features)
    
    logger.info(f"Saving model to {config['train']['model_path']}")
    import os
    os.makedirs(os.path.dirname(config['train']['model_path']), exist_ok=True)
    joblib.dump(model, config['train']['model_path'])

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/stages/train.py <config.yaml>")
    config_path = sys.argv[1]
    train_model(load_config(config_path))
