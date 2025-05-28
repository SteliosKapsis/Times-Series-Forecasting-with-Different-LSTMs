# app.py
import os
import json
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential, Model, model_from_json  # type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, RepeatVector, TimeDistributed, Input, Attention, Concatenate  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping  # type: ignore
import tensorflow as tf  # type: ignore
from itertools import product

import config

# Ensure results directory exists
os.makedirs(config.RESULTS_DIR, exist_ok=True)


def load_and_preprocess():
    df = pd.read_csv(config.DATA_PATH)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df.set_index('Datetime', inplace=True)

    # feature engineering
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['year'] = df.index.year

    features = ['PJME_MW', 'hour', 'dayofweek', 'month', 'year']
    data = df[features].values
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    return scaled_data, scaler


def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length][0])
    return np.array(X), np.array(y)


def create_seq2seq(data, seq_length, horizon):
    X, y = [], []
    for i in range(len(data) - seq_length - horizon):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length:i + seq_length + horizon, 0])
    return np.array(X), np.array(y)

# Model builders (referencing global X for feature dimension)

def build_lstm(lr=0.001, units=64, drop=0.2):
    model = Sequential([
        LSTM(units, input_shape=(config.SEQ_LENGTH, X.shape[2])),
        Dropout(drop),
        Dense(1)
    ])
    model.compile(optimizer=Adam(lr), loss='mse')
    return model


def build_bidirectional(lr=0.001, units=64, drop=0.2):
    model = Sequential([
        Bidirectional(LSTM(units), input_shape=(config.SEQ_LENGTH, X.shape[2])),
        Dropout(drop),
        Dense(1)
    ])
    model.compile(optimizer=Adam(lr), loss='mse')
    return model


def build_stacked(lr=0.001, units=64, drop=0.2):
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(config.SEQ_LENGTH, X.shape[2])),
        LSTM(units // 2),
        Dropout(drop),
        Dense(1)
    ])
    model.compile(optimizer=Adam(lr), loss='mse')
    return model


def build_seq2seq_attention(lr=0.001, units=64, drop=0.2):
    enc_inputs = Input(shape=(config.SEQ_LENGTH, X.shape[2]))
    enc_seq = LSTM(units, return_sequences=True)(enc_inputs)
    enc_vec = LSTM(units, return_sequences=False)(enc_inputs)
    dec_inputs = RepeatVector(config.HORIZON)(enc_vec)
    dec_seq = LSTM(units, return_sequences=True)(dec_inputs)
    attention = Attention(name='attention_layer')([dec_seq, enc_seq])
    concat = Concatenate()([dec_seq, attention])
    out = TimeDistributed(Dense(1))(concat)
    model = Model(enc_inputs, out)
    model.compile(optimizer=Adam(lr), loss='mse')
    return model


def main(selected_models):
    # Load & preprocess
    scaled_data, scaler = load_and_preprocess()

    # Create sequences
    global X, y, X_seq, y_seq
    X, y = create_sequences(scaled_data, config.SEQ_LENGTH)
    X_seq, y_seq = create_seq2seq(scaled_data, config.SEQ_LENGTH, config.HORIZON)

    # Train/test split
    split = int(0.8 * len(X))
    split_seq = int(0.8 * len(X_seq))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    X_train_seq, X_test_seq = X_seq[:split_seq], X_seq[split_seq:]
    y_train_seq, y_test_seq = y_seq[:split_seq], y_seq[split_seq:]

    early_stop = EarlyStopping(monitor='val_loss', patience=config.PATIENCE, restore_best_weights=True)

    # Tune Seq2Seq+Attention
    best_loss, best_params = float('inf'), None
    all_combinations = list(product(config.PARAM_GRID['learning_rate'],
                                    config.PARAM_GRID['lstm_units'],
                                    config.PARAM_GRID['dropout']))
    for idx, (lr, units, drop) in enumerate(all_combinations, 1):
        print(f"🔍 Tuning Seq2Seq+Attention: {idx}/{len(all_combinations)}")
        temp_model = build_seq2seq_attention(lr, units, drop)
        hist = temp_model.fit(
            X_train_seq, y_train_seq.reshape(-1, config.HORIZON, 1),
            validation_data=(X_test_seq, y_test_seq.reshape(-1, config.HORIZON, 1)),
            epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
            callbacks=[early_stop], verbose=1
        )
        val_loss = hist.history['val_loss'][-1]
        print(f"Val Loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_params = val_loss, (lr, units, drop)
    print(f"🏆 Best Seq2Seq+Attention params: lr={best_params[0]}, units={best_params[1]}, dropout={best_params[2]}")

    # Initialize models dict
    models_info = {
        'LSTM': {
            'model': build_lstm(0.001), 'X_train': X_train, 'y_train': y_train,
            'X_test': X_test, 'y_test': y_test, 'seq2seq': False
        },
        'Bidirectional LSTM': {
            'model': build_bidirectional(0.001), 'X_train': X_train, 'y_train': y_train,
            'X_test': X_test, 'y_test': y_test, 'seq2seq': False
        },
        'Stacked LSTM': {
            'model': build_stacked(0.001), 'X_train': X_train, 'y_train': y_train,
            'X_test': X_test, 'y_test': y_test, 'seq2seq': False
        },
        'Seq2Seq+Attention': {
            'model': build_seq2seq_attention(*best_params), 'X_train': X_train_seq, 'y_train': y_train_seq,
            'X_test': X_test_seq, 'y_test': y_test_seq, 'seq2seq': True
        }
    }

    results = {}

    # Train, evaluate, save each model
    for name, info in models_info.items():
        if 'all' not in selected_models and name not in selected_models:
            continue
        print(f"\nTraining & evaluating {name}...")
        y_tr_mod = info['y_train'].reshape(-1, config.HORIZON, 1) if info['seq2seq'] else info['y_train']
        y_te_mod = info['y_test'].reshape(-1, config.HORIZON, 1) if info['seq2seq'] else info['y_test']
        hist = info['model'].fit(
            info['X_train'], y_tr_mod,
            epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
            validation_data=(info['X_test'], y_te_mod),
            callbacks=[early_stop], verbose=1
        )

        # Predictions & rescale
        pred = info['model'].predict(info['X_test'])
        pred_flat = pred.reshape(-1, 1)
        true_flat = info['y_test'].reshape(-1, 1)

        tmp = np.zeros((len(true_flat), scaled_data.shape[1]))
        tmp[:, 0] = pred_flat.flatten()
        y_pred_rescaled = scaler.inverse_transform(tmp)[:, 0]
        tmp[:, 0] = true_flat.flatten()
        y_true_rescaled = scaler.inverse_transform(tmp)[:, 0]

        rmse = np.sqrt(mean_squared_error(y_true_rescaled, y_pred_rescaled))
        mae = mean_absolute_error(y_true_rescaled, y_pred_rescaled)

        # Save architecture & weights
        arch = info['model'].to_json()
        fname = name.replace(' ', '_')
        with open(os.path.join(config.RESULTS_DIR, f"{fname}.json"), 'w') as f:
            json.dump({'architecture': arch, 'rmse': rmse, 'mae': mae}, f)
        info['model'].save_weights(os.path.join(config.RESULTS_DIR, f"{fname}_weights.h5"))

        # Save history and predictions
        with open(os.path.join(config.RESULTS_DIR, f"{fname}_history.json"), 'w') as f:
            json.dump(hist.history, f)
        pd.DataFrame({'y_true': y_true_rescaled, 'y_pred': y_pred_rescaled}) \
           .to_csv(os.path.join(config.RESULTS_DIR, f"{fname}_preds.csv"), index=False)

        results[name] = {
            'history': hist,
            'y_pred': y_pred_rescaled,
            'y_true': y_true_rescaled,
            'rmse': rmse,
            'mae': mae,
            'model': info['model']
        }

    # Summary metrics
    summary = {name: {'rmse': res['rmse'], 'mae': res['mae']} for name, res in results.items()}
    with open(os.path.join(config.RESULTS_DIR, 'metrics_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # Plotting
    # Attention heatmap
    if 'Seq2Seq+Attention' in results:
        attn_model = results['Seq2Seq+Attention']['model']
        # Extract attention weights from last batch (approximate)
        sample_enc = X_test_seq[:1]
        enc_out, _ = attn_model.layers[1].output, attn_model.layers[2].output
        attn_weights = attn_model.get_layer('attention_layer').get_weights()[0]
        plt.figure(figsize=(10, 8))
        plt.imshow(attn_weights)
        plt.colorbar()
        plt.xlabel('Encoder Timesteps')
        plt.ylabel('Decoder Timesteps')
        plt.title('Attention Weights Heatmap')
        plt.savefig(os.path.join(config.RESULTS_DIR, 'attention_weights.png'))
        plt.close()

    # Validation Loss Comparison
    plt.figure(figsize=(10, 6))
    for name, res in results.items():
        plt.plot(res['history'].history['val_loss'], label=f'{name} Val Loss')
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'validation_loss_comparison.png'))
    plt.close()

    # MAE Comparison
    plt.figure(figsize=(10, 6))
    names, maes = zip(*[(name, res['mae']) for name, res in results.items()])
    plt.bar(names, maes)
    plt.title('MAE Comparison')
    plt.ylabel('MAE')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'mae_comparison.png'))
    plt.close()

    # Prediction Comparison (first 500)
    plt.figure(figsize=(15, 6))
    for name, res in results.items():
        plt.plot(res['y_true'][:500], label='True' if name == list(results)[0] else '')
        plt.plot(res['y_pred'][:500], label=f'{name} Prediction')
    plt.title('Prediction Comparison (First 500 Steps)')
    plt.xlabel('Time Step')
    plt.ylabel('PJME_MW')
    plt.legend()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'prediction_comparison.png'))
    plt.close()

#To run every model independently run the commands in terminal: python app.py --models LSTM (To run LSTM)
#python app.py --models "Bidirectional LSTM" (To run "Bidirectional LSTM")
#python app.py --models "Stacked LSTM" (To run "Stacked LSTM")
#python app.py --models "Seq2Seq+Attention" (To run "Seq2Seq+Attention")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train and evaluate time series models')
    parser.add_argument('--models', nargs='*', default=['all'],
                        help='List of models to run: LSTM, "Bidirectional LSTM", "Stacked LSTM", "Seq2Seq+Attention", or all')
    args = parser.parse_args()
    main(args.models)

