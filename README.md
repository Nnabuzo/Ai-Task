# Author: Buzo


This script handles:
1. Data loading from UCI Household Power Consumption dataset
2. Missing value imputation
3. Target variable normalization
4. Preparation for LSTM sequence generation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import warnings

# Suppress FutureWarnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)

# Constants
DATA_PATH = r"C:\Users\Neigh\Downloads\individual+household+electric+power+consumption (1)\household_power_consumption.txt"
TARGET_COL = 'Global_active_power'  # Primary forecasting target
SEQ_LENGTH = 168  # 1 week of hourly data for LSTM sequences

def load_and_preprocess_data(filepath):
    """
    Load and preprocess household power consumption data.
    
    Args:
        filepath (str): Path to the dataset file
        
    Returns:
        tuple: (data, target_scaled, scaler) or (None, None, None) on failure
    """
    try:
        # 1. Data Loading
        print("\n[1/3] Loading data...")
        data = pd.read_csv(
            filepath,
            sep=';',
            parse_dates={'datetime': ['Date', 'Time']},
            infer_datetime_format=True,
            low_memory=False,
            na_values=['?', 'nan'],
            dtype={
                'Global_active_power': 'float32',
                'Global_reactive_power': 'float32',
                'Voltage': 'float32',
                'Global_intensity': 'float32',
                'Sub_metering_1': 'float32',
                'Sub_metering_2': 'float32',
                'Sub_metering_3': 'float32'
            }
        )
        
        print(f"✔ Data loaded successfully! Shape: {data.shape}")
        print("\nSample data:")
        print(data.head(3))
        
        # 2. Missing Value Handling
        print("\n[2/3] Handling missing values...")
        data.ffill(inplace=True)  # Forward fill (updated syntax)
        missing_count = data.isna().sum().sum()
        print(f"✔ Missing values after treatment: {missing_count}")
        
        # 3. Target Variable Preparation
        print("\n[3/3] Preparing target variable...")
        target = data[TARGET_COL].values.reshape(-1, 1)
        
        # Initialize and fit scaler
        scaler = MinMaxScaler()
        target_scaled = scaler.fit_transform(target)
        
        print("✔ Normalisation completed!")
        print(f"Original range: [{target.min()}, {target.max()}] kW")
        print(f"Scaled range: [{target_scaled.min()}, {target_scaled.max()}]")
        print("\nSample scaled values:")
        print(target_scaled[:5].flatten())
        
        return data, target_scaled, scaler
        
    except FileNotFoundError:
        print("✖ Error: File not found. Please verify the path.")
    except Exception as e:
        print(f"✖ An unexpected error occurred: {str(e)}")
    return None, None, None

# Execute preprocessing pipeline
if __name__ == "__main__":
    data, target_scaled, scaler = load_and_preprocess_data(DATA_PATH)
    
    if data is not None:
        # Next steps placeholder
        print("\nPreprocessing complete! Ready for:")
        print("- Sequence generation for LSTM")
        print("- Model training")
        print("- Hyperparameter optimisation")



def value_iteration(transitions, rewards, gamma=0.9, max_iter=1000, tol=1e-6):
    """
    Solves MDP using value iteration algorithm
    
    Args:
        transitions: pd.DataFrame of state transition probabilities
        rewards: dict of state rewards
        gamma: discount factor
        max_iter: maximum iterations
        tol: convergence tolerance
        
    Returns:
        dict: Optimal state values
    """
    states = transitions.columns
    V = {s: 0 for s in states}
    
    for i in range(max_iter):
        delta = 0
        for s in states:
            v_old = V[s]
            # Bellman equation - fixed parentheses
            V[s] = max(
                sum(p * (rewards[s] + gamma * V[s_next]) 
                for s_next, p in transitions.loc[s].items())
            )
            delta = max(delta, abs(v_old - V[s]))
        
        if delta < tol:
            print(f"Converged after {i} iterations")
            break
    
    return V
