"""
    Forecast machine degradation trajectory by combining One-Class SVM and LSTM.

    This function models the degradation trend extracted from early operating
    history (files 1-500) and projects the remaining useful life (RUL) trajectory
    ahead (files 501-1006) using an autoregressive velocity-based approach.

    Args:
        file_trend (pd.DataFrame): DataFrame containing sequential health indicators
            indexed by 'file_number', with 'mean_health_indicator_smooth'.

    Returns:
        pd.DataFrame: Forecasted trajectory (files 501 to 1006) under
            'predicted_health_indicator'.
"""

# ===========================================
# 1. Required packages for signal analysis
# ===========================================
import re
import os
import pandas as pd
import numpy as np
import scipy.io as sio
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.svm import OneClassSVM
import tensorflow as tf



# ==============================================
# 2. Project paths and configuration parameters
# ==============================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"                   
DATA_DIR.mkdir(parents=True, exist_ok=True)                                    
WINDOW_SIZE = 4096                 
STEP_SIZE = 2048
HEALTH_PATH= DATA_DIR/'Acc_1to336'
SEMI_PATH=DATA_DIR/'Acc_337to671'

OP_METADATA = {
    1: {"speed_hz": 15.0, "torque_nm": 18.0},
    2: {"speed_hz": 12.5, "torque_nm": 22.0},
    3: {"speed_hz": 15.0, "torque_nm": 22.0},
    4: {"speed_hz": 17.5, "torque_nm": 18.0},
    5: {"speed_hz": 12.5, "torque_nm": 24.0},
    }


# =======================================================
# 3. Signal processing and degradation modeling pipeline
# =======================================================
def load_single_mat(file_path: str):
    """Load raw vibration acceleration signal from a MAT file.
    
    Extracts the 1D signal along with sampling rate and operating condition metadata
    such as shaft speed and torque from predefined specifications.
    """
    data = sio.loadmat(file_path)
    if 'y' not in data:
        raise KeyError(
            f"signal not found in {file_path}")
    fs_val = data["Fs"][0, 0]
    op_val = int(data["OP"][0, 0])
    signal = data["y"].ravel().astype(
        np.float32, copy=False)
    op_info = OP_METADATA[op_val]
    speed = op_info["speed_hz"]
    torque = op_info["torque_nm"]

    return signal, fs_val, op_val, speed, torque



def preprocess_signal(signal: np.ndarray) -> np.ndarray:

    """
    Remove DC offset (mean shift) caused by static load or sensor bias.
    Ensures vibration dynamics oscillate strictly around zero.
    """
    return signal - np.mean(signal)


def extract_features_from_window(windows: np.ndarray, fs: float) -> dict:
    """
    Strips DC offset, computes time-domain statistical metrics,
    impulse indicators, and spectral centroid from a single signal window.
    """
    x = np.asarray(windows, dtype=float)
    eps = 1e-12  # Numerical stability constant to prevent division by zero

    abs_x = np.abs(x)
    
    # Base values
    peak = np.max(abs_x,axis=-1)
    mean_abs = np.mean(abs_x,axis=-1)
    rms = np.sqrt(np.mean(x ** 2,axis=-1))

    # 2. Time-domain and vibration indicators
    crest_factor = peak / (rms + eps)
    shape_factor = rms / (mean_abs + eps)
    
    # Impulse Factor: Sensitive to early impacts in gear tooth failure
    impulse_factor = peak / (mean_abs + eps)

    # Mean of square root amplitudes for Margin Factor denominator
    mean_sqrt = np.mean(np.sqrt(abs_x), axis=-1)

    # Margin Factor: Sensitive to gradual degradation and wear in advanced stages
    margin_factor = peak / ((mean_sqrt ** 2) + eps)

    # 3. Frequency-domain: Spectral Centroid
    n_samples = windows.shape[-1]

    # Precompute Hann window and frequencies once for all windows
    hann_win = np.hanning(n_samples).astype(np.float32)
    frequencies = np.fft.rfftfreq(n_samples, d=1.0 / fs).astype(np.float32)

    # Apply window and 2D FFT along the last axis
    windowed_windows = windows * hann_win
    spectrum = np.abs(np.fft.rfft(windowed_windows, axis=-1))
    
    # Compute spectral centroid to detect high-frequency energy shifts caused by fault progression
    spectral_centroid = np.sum(frequencies * spectrum, axis=-1) / (np.sum(spectrum,axis=-1) + eps)

    return {
        "RMS": rms,
        "Peak": peak,
        "Crest Factor":crest_factor,
        "Kurtosis": kurtosis(x,
            fisher=False,axis=-1),
        "Skewness": skew(x,axis=-1),
        "Shape Factor": shape_factor,
        "Impulse Factor": impulse_factor,
        "Margin Factor": margin_factor,
        "Spectral Centroid":spectral_centroid,
    }



def build_dataset_registry(
    data_dir: str, window_size: int = WINDOW_SIZE, step_size: int = STEP_SIZE) -> pd.DataFrame:
    """Build the main feature table from raw MAT files.

    Uses `load_single_mat`, `preprocess_signal`, and `extract_features_from_window`
    to process raw signals and returns a merged DataFrame ready for model training.
    """
    records = []                        # Store the processed features of the current file to merge later
    if not os.path.exists(data_dir):    # Check if dataset directory exists; fail early if the path is missing
        raise FileNotFoundError(
        f"Dataset directory '{data_dir}' does not exist.")
    
    sub_dirs = [
        "Acc_1to336",
        "Acc_337to671",
        "Acc_672to1006"]

    # Store paths to all MAT files found in the dataset folders
    all_mat_paths = []          
    data_dir=Path(data_dir)
    for sub_dir in sub_dirs:
        current_folder = data_dir / sub_dir
        for root, _, files in os.walk(str(current_folder)):
            for file in (files):
                if file.endswith('.mat'):
                    path = os.path.join(root, file)
                    all_mat_paths.append(path)

    # Sort MAT file paths by file number and count the files                 
    all_mat_paths.sort(key=lambda p: int(re.search(r"Acc_(\d+)\.mat", p).group(1)))
    total_files = len(all_mat_paths)

    for i, path in enumerate(all_mat_paths, start=1):                # Add a 1-based counter to each file path for progress tracking
        current_file_name = os.path.basename(path)
        print(f"[{i}/{total_files}] Processing file: {current_file_name} ...", flush=True)
        signal, fs_val, op_val, speed, torque=load_single_mat(path) # Load the signal and its sampling and operating information
        clean_signal = preprocess_signal(signal)                    # Remove noise from the raw signal

        # Create window views efficiently without copying the signal
        windows = sliding_window_view(
            clean_signal, window_shape=window_size)[::step_size]
        # Extract time-domain features
        feats = extract_features_from_window(windows=windows,fs=fs_val)


        # Build a DataFrame directly for this file's windows
        file_df = pd.DataFrame(feats)
        file_df["load"] = np.float32(torque)
        file_df["op_val"] = int(op_val)
        file_df["fs"] = np.float32(fs_val)
        file_df["duration_sec"] = np.float32(len(signal) / fs_val)
        file_df["shaft_speed_hz"] = np.float32(speed)
        file_df["file_name"] = current_file_name

        records.append(file_df)                          # Add this file's window data to the records list
    dataset_df = pd.concat(records, ignore_index=True)   # Combine all file DataFrames into one DataFrame
    return dataset_df


def scale_features(
        dataset_df: pd.DataFrame,baseline_max_file_idx:int=200):
    """
    Scale vibration features so they can be fairly compared and used by the anomaly detector.
    Fit the scaler on healthy baseline data only, then apply it to the full dataset.
    """
    # Exclude metadata columns because they are not vibration features to scale
    metadata_cols = [
        "file_name",
        "fs",
        "duration_sec",
        "op_val"]

    # Select all columns except metadata as model features
    feature_cols = [col for col in dataset_df.columns if col not in metadata_cols]
    # Convert feature columns to float32 for memory efficiency and model compatibility
    dataset_df[feature_cols] = dataset_df[feature_cols].astype(np.float32)

    # Extract the file numbers from the metadata column for filtering
    file_numbers = dataset_df["file_name"].str.extract(r"Acc_(\d+)\.mat")[0].astype(int)

    # Separate the baseline (healthy) data range based on file numbers (e.g., up to file 200)
    train_mask = file_numbers <= baseline_max_file_idx

    df_train = dataset_df.loc[train_mask]

    # Initialize and fit the scaler exclusively on the healthy baseline data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train[feature_cols])
    X_all_scaled = scaler.transform(dataset_df[feature_cols])
    
    return X_train_scaled, X_all_scaled, feature_cols, scaler



def train_ocsvm_model(
    x_train ,
    kernel: str = "rbf",                # Use RBF to learn flexible boundaries around healthy data
    gamma: str = "scale",               # Automatically set RBF influence based on the data
    nu: float = 0.05 ) -> OneClassSVM:  # Allow 5% of healthy training data outside the learned boundary
    """
    Train a One-Class SVM on healthy baseline features.
    Return the fitted model for detecting anomalous data.
    """

    # 1. Initialize One-Class SVM model with specified hyperparameters
    model = OneClassSVM(kernel=kernel, gamma=gamma, nu=nu)

    # 2. Fit the model exclusively on the healthy baseline features
    model.fit(x_train)

    return model



def score_windows_by_file(
    dataset_df: pd.DataFrame, x_all_scaled: np.ndarray, model: OneClassSVM ) -> pd.DataFrame:
    """Score each signal window by file and return the results.

    Args:
        dataset_df: DataFrame containing window features and file names.
        x_all_scaled: Scaled feature array aligned with the rows in dataset_df.
     model: Trained OneClassSVM model used to score each window.

    Returns:
        A copy of dataset_df with a health_indicator column containing
        the decision score for each window.
    """
    results_df = dataset_df.copy()
    results_df["health_indicator"] = np.nan

    file_groups = results_df.groupby("file_name", sort=False).indices
    health_col_index = results_df.columns.get_loc("health_indicator")
    total_files = len(file_groups)

    # Yellow terminal text color
    YELLOW = "\033[93m"
    RESET = "\033[0m"

    for i, (file_name, positions) in enumerate(file_groups.items(), start=1):
        # Calculate scores for all windows in this file at once
        file_scores = model.decision_function(x_all_scaled[positions]).ravel()  #ravel: Flatten scores array to 1D

        # Store scores in the corresponding DataFrame rows
        results_df.iloc[positions, health_col_index] = file_scores

        # Calculate the mean score and print it in yellow
        mean_health = file_scores.mean()
        print(
            f"{YELLOW}[{i}/{total_files}] File: {file_name} -> Mean Health Indicator: {mean_health:.6f}{RESET}",
            flush=True,
        )


    return results_df

def forecast_health_lstm(file_trend: pd.DataFrame) -> pd.DataFrame:
    """Forecast health indicators for files 501 through 1006 using an LSTM.

    Train on the first 500 files, then recursively predict future changes.
    Return the forecast values in a DataFrame indexed by file number.
    """
    history_size = 500
    last_forecast_file = 1006
    score_column = "mean_health_indicator_smooth"

    tf.keras.utils.set_random_seed(42)

    if "file_number" in file_trend.columns:  
            file_trend = file_trend.set_index("file_number")  # Ensure file_number is the index

    history = (
        file_trend[score_column]
        .reindex(range(1, history_size + 1))
        .to_numpy(dtype=np.float32)
        .reshape(-1, 1) #Reshape dynamically to (N, 1)
    )
    # Ensure no NaN or Inf values exist before training
    if not np.isfinite(history).all():
        raise ValueError("Files 1 through 500 must each have a finite health score.")
    # 1. Compute step-by-step difference (velocity/slope)
    diff_history = np.diff(history, axis=0)
    scaler = StandardScaler()
    history_scaled = scaler.fit_transform(diff_history).astype(np.float32)

    window_size = 50
    x_list, y_list = [], []
    
    # Slide window of size 50 across history
    for i in range(len(history_scaled) - window_size):
        x_list.append(history_scaled[i : i + window_size])
        y_list.append(history_scaled[i + window_size])

    x_train = np.array(x_list)  # Shape: (450, 50, 1)
    y_train = np.array(y_list)  # Shape: (450, 1)
    # 1. Define a simple LSTM model
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(32, input_shape=(window_size, 1)),
        tf.keras.layers.Dense(1),
    ])
    
    # 2. Compile model with Adam optimizer and Mean Squared Error loss
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="mse")
    # 3. Train on history (files 1 to 500)
    model.fit(x_train, y_train, epochs=200, verbose=0)

    predictions = []
    # Start with the last 50 points of history
    current_input = history_scaled[-window_size:][None, :, :]  # Shape: (1, 50, 1)
    #for file_number in range(501, 1007):
    current_level = float(history[-1, 0])
    for file_number in range(501, last_forecast_file + 1):
        next_diff_scaled = model.predict(current_input, verbose=0)[0, 0]

    # Convert predicted difference back to real scale
        predicted_diff = scaler.inverse_transform(np.array([[next_diff_scaled]]))[0, 0]

    # Accumulate the degradation step
        current_level = current_level + predicted_diff
        predictions.append(current_level)

        # Slide the 50-point window forward
        next_point_arr = np.array([[[next_diff_scaled]]], dtype=np.float32)
        current_input = np.concatenate([current_input[:, 1:, :], next_point_arr], axis=1)

    # Convert predictions back to original scale
    predictions_array = np.array(predictions, dtype=np.float32).reshape(-1, 1)
    predictions_original_scale = scaler.inverse_transform(predictions_array).ravel()

    # Build output DataFrame for files 501 to 1006
    forecast_df = pd.DataFrame({
        "file_number": range(history_size + 1, last_forecast_file + 1),
        "predicted_health_indicator": predictions
    }).set_index("file_number")

    return forecast_df



if __name__ == "__main__":
    baseline_max_file_idx = 200 

    # 1. Read the files and build one row of features per window
    dataset_df = build_dataset_registry(data_dir=str(DATA_DIR))
    X_train_scaled, X_all_scaled, feature_cols, scaler = scale_features(
        dataset_df=dataset_df
    )


    # 2.Train the One-Class SVM on healthy baseline data
    model = train_ocsvm_model(
        x_train=X_train_scaled,
        kernel="rbf",
        gamma="scale",
        nu=0.05,
    )

    # 3. Pass windows to the trained model one at a time
    results_df = score_windows_by_file(
        model=model,
        x_all_scaled=X_all_scaled,
        dataset_df=dataset_df,
    )

    # 4. Extract file numbers and summarize window scores per file
    results_df["file_number"] = (
        results_df["file_name"]
        .str.extract(r"Acc_(\d+)\.mat")[0]
        .astype(int)
    )


    # 5.Group window-level scores by file and calculate one mean health score per file.
    file_trend = (
        results_df.groupby("file_number", sort=True)
        .agg(
            mean_health_indicator=("health_indicator", "mean")
        )
        .reset_index()
    )

    # 6.Smooth the per-file mean health scores using a centered rolling average.
    SMOOTH_WINDOW = 11
    file_trend["mean_health_indicator_smooth"] = (
        file_trend["mean_health_indicator"]
        .rolling(window=SMOOTH_WINDOW, center=True, min_periods=1)
        .mean()
    )


    forecast_df = forecast_health_lstm(file_trend)
    print(forecast_df.head())

    # 6. Plot the trend across files (Single Plot)
    fig, axes = plt.subplots(figsize=(12, 6))

    # Actual SVM trend (Red)
    axes.plot(
        file_trend["file_number"],
        file_trend["mean_health_indicator_smooth"],
        color="red",
        label="Actual (One-Class SVM)",
    )
    # Forecasted LSTM trend (Blue)
    axes.plot(
        forecast_df.index,
        forecast_df["predicted_health_indicator"],
        color="blue",
        linestyle="--",
        label="Forecast (LSTM)",
    )
    axes.axhline(0, color="black", linestyle="--", alpha=0.5)
    axes.axvline(baseline_max_file_idx, color="gray", linestyle=":")
    axes.set_ylabel("Mean decision score")
    axes.grid(True)
    axes.legend()
    plt.tight_layout()
    plt.show()


