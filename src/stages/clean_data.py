import yaml
import sys
import pandas as pd
import sys, os
sys.path.append(os.getcwd())
from src.loggers import get_logger

logger = get_logger('CLEAN_DATA')

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def clean_dataset(config):
    df = pd.read_csv(config['data']['raw_dataset_path'])
    logger.info(f"Loaded raw dataset with shape: {df.shape}")
    
    # Drop uninformative columns and description as negotiated
    cols_to_drop = ['id', 'url', 'region_url', 'image_url', 'VIN', 'county', 'description']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')
    
    # Clean price
    q_low = df['price'].quantile(0.01)
    q_hi  = df['price'].quantile(0.99)
    df = df[(df['price'] > q_low) & (df['price'] < q_hi)]
    
    # Clean year
    df = df[df['year'] > 1900]
    
    # Remove rows without price or posting date
    df = df.dropna(subset=['price', 'posting_date', 'year'])
    
    logger.info(f"Shape after cleaning: {df.shape}")
    df.to_csv(config['data']['cleaned_dataset_path'], index=False)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/stages/clean_data.py <config.yaml>")
    config_path = sys.argv[1]
    clean_dataset(load_config(config_path))
