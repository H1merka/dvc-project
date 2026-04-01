import yaml
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
import sys, os
sys.path.append(os.getcwd())
from src.loggers import get_logger

logger = get_logger('FEATURE_GEN')

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def generate_features(config):
    df = pd.read_csv(config['data']['cleaned_dataset_path'])
    
    # Fix parsing of complex ISO datetime strings
    df['posting_date'] = pd.to_datetime(df['posting_date'], utc=True)
    
    # Feature Engineering
    df['car_age'] = df['posting_date'].dt.year - df['year']
    df['car_age'] = df['car_age'].apply(lambda x: max(1, x)) # Avoid division by zero
    
    df['odometer'] = df.groupby(['manufacturer', 'model'])['odometer'].transform(lambda x: x.fillna(x.median()))
    df['odometer'] = df['odometer'].fillna(df['odometer'].median()) # Global fallback
    
    df['mileage_per_year'] = df['odometer'] / df['car_age']
    
    # Extract temporal features
    df['post_month'] = df['posting_date'].dt.month
    df['post_day'] = df['posting_date'].dt.dayofweek
    
    # Drop intermediate columns
    df = df.drop(columns=['posting_date'])
    
    # Fill categorical na with unknown
    cat_cols = df.select_dtypes(include=['object']).columns
    df[cat_cols] = df[cat_cols].fillna('unknown')
    
    # Split
    logger.info("Splitting dataset")
    train, test = train_test_split(df, test_size=config['train']['test_size'], random_state=config['train']['random_state'])
    
    train.to_csv(config['data']['trainset_path'], index=False)
    test.to_csv(config['data']['testset_path'], index=False)
    logger.info(f"Train/test splits saved.")

if __name__ == "__main__":
    config_path = sys.argv[1]
    generate_features(load_config(config_path))
