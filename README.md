# Demand Forecasting (LSTM)

Brief PyTorch pipeline for store-item daily sales forecasting.

## Project Structure
- `utils/preprocess.py`: feature engineering and sequence builders
- `model/lstm.py`: LSTM + attention forecaster (`output_size=1` or multi-horizon)
- `engine/train.py`: training loop (MSE loss, MAE metric, scheduler, early stopping, checkpoints)
- `engine/test.py`: inference helper
- `utils/plot.py`: validation/forecast plotting helpers
- `run_model.ipynb`: notebook workflow

## Data
- `data/train.csv`: `date, store, item, sales`
- `data/test.csv`: `id, date, store, item`

## Workflow
1. Load train/test CSV.
2. Run preprocessing:
   - lag features (`1, 7, 30`)
   - rolling means (`7, 30`)
   - temporal features (`day_of_week`, `month`)
   - min-max scaling
3. Build sequences:
   - one-step: `create_lstm_sequences(...)`
   - multi-horizon (e.g. 90-day): `create_lstm_sequences_multihorizon(...)`
4. Split train/validation with `split_train_valid(...)`.
5. Train model with `engine.train.train(...)`.
6. Validate and plot predictions with `utils.plot`.
7. Predict test set and build submission (`id, sales`).

# Model
The model is an LSTM-based forecaster with attention pooling over timesteps.
It supports:
- one-step forecasting with `output_size=1`
- multi-horizon forecasting (for example 90 days) with `output_size=90`

Main components:
- input projection and normalization
- LSTM encoder for temporal patterns
- attention layer to weight important timesteps
- MLP prediction head for final output

# Limitation
This project currently runs only 10 epochs due to limited compute resources.
