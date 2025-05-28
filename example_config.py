import os

"""
Configuration file for sensitive paths.
Add this file to .gitignore to keep paths private.
"""

# Path to the hourly PJME data CSV
DATA_PATH = r'C:\Users\...\...\PJME_hourly.csv'

# Directory where models and plots will be saved
RESULTS_DIR = 'results'  

# Sequence and forecasting horizon
SEQ_LENGTH = 24 * 7
HORIZON = 24

# Hyperparameter grid for Seq2Seq+Attention tuning
PARAM_GRID = {
    'learning_rate': [0.001, 0.0005],
    'lstm_units': [64, 128],
    'dropout': [0.2, 0.3]
}

# Training settings
EPOCHS = 30
BATCH_SIZE = 64
PATIENCE = 5