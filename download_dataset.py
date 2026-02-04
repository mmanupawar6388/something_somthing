"""
Download Kaggle Resume Dataset
"""
import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

def download_dataset():
    """Download resume dataset from Kaggle"""
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    try:
        api = KaggleApi()
        api.authenticate()
        print("Kaggle authentication successful!")
        
        # Download dataset
        print("Downloading dataset...")
        api.dataset_download_files('snehaanbhawal/resume-dataset', path='data', unzip=True)
        
        print("Dataset downloaded successfully!")
        
        # List files
        for root, dirs, files in os.walk('data'):
            for file in files:
                print(os.path.join(root, file))
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nTo download manually:")
        print("1. Go to https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset")
        print("2. Download the dataset")
        print("3. Extract to the 'data' folder")

if __name__ == "__main__":
    download_dataset()
