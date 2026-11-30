# Monthly Sunspot Number Forecasting with LSTM

Forecasting next month's sunspot number from the previous 11 years (one full solar cycle), comparing a SimpleRNN and an LSTM built in TensorFlow/Keras.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ganeshu15/lstm-sunspot-forecasting/blob/main/LSTM_Sunspot_Forecasting.ipynb)

---

## 1. Introduction

Recurrent Neural Networks (RNNs) are designed for **sequential data**: data where the order of observations carries meaning. At each time step an RNN combines the current input with a hidden state that summarises everything it has seen so far. A plain RNN struggles to keep information over long sequences because of the **vanishing gradient problem**. The **Long Short-Term Memory (LSTM)** network solves this with a cell state and three gates (forget, input, output) that control what is kept, added and passed on.

This project applies both architectures to a real scientific time series that needs long memory: the monthly number of sunspots on the Sun. It covers the full workflow: data loading, exploration, preprocessing, modelling, evaluation and interpretation.

## 2. Case Description

**Problem.** Given the monthly sunspot numbers of the last 132 months (11 years), predict the sunspot number of the next month.

**Why it matters.** Sunspots are the visible sign of solar magnetic activity. High activity brings more solar flares and coronal mass ejections, which cause geomagnetic storms that can:
- damage or drag down **satellites** and disturb **GPS** accuracy,
- interrupt **HF radio** and aviation communication,
- induce currents that threaten **power grids**.

Space-weather agencies therefore forecast sunspot activity to plan satellite operations and protect infrastructure.

**Why it fits RNN/LSTM.** Sunspot numbers follow an irregular cycle of about 11 years. To know whether activity will rise or fall, a model must remember where the current cycle started, which means looking back many years. This is a **long-term dependency** problem, the exact case LSTM was designed for.

**Task type.** Univariate, one-step-ahead time-series regression (sequence-to-one).

**Success criteria.** The recurrent models should beat a **naive persistence baseline** ("next month = this month"), and the comparison should show whether LSTM's gates help over a SimpleRNN with a long input window.

## 3. Data Description

| Item | Detail |
|---|---|
| Dataset | Monthly Mean Total Sunspot Number |
| Original source | SILSO, Royal Observatory of Belgium |
| Access | [Public GitHub mirror (CSV)](https://raw.githubusercontent.com/jbrownlee/Datasets/master/monthly-sunspots.csv) |
| Period | January 1749 – December 1983 |
| Records | 2,820 monthly observations, no missing values |
| Columns | `Month` (monthly timestamp), `Sunspots` (mean sunspot number) |
| Range | 0 to 253.8, mean ≈ 51.3, standard deviation ≈ 43.4 |

![EDA](figures/eda.png)

The time plot shows about 21 solar cycles. The periodogram confirms a dominant cycle of **about 11.2 years**. Every cycle has a different peak height and shape, and the month-to-month values are noisy, so the model cannot simply copy the previous cycle.

**Preprocessing**
1. **Chronological split** (no shuffling, so the model never sees the future):
   - Train: 1749–1940 (2,304 months)
   - Validation: 1941–1960 (240 months)
   - Test: 1961–1983 (276 months, about two full solar cycles)
2. **Min–max scaling** to [0, 1], fitted on the training set only to avoid data leakage.
3. **Sliding windows:** each sample is 132 consecutive months (input shape `(132, 1)`) and the target is month 133. The last 132 months of the previous split are prepended so every validation and test month gets a prediction.

## 4. Performance Analysis

### Model setup
| Setting | Value |
|---|---|
| Architecture | Recurrent layer (64 units) → Dropout(0.2) → Dense(1) |
| Models compared | `SimpleRNN`, `LSTM` (same structure, only the cell differs) |
| Window length | 132 months (11 years) |
| Loss | Mean Squared Error |
| Optimiser | Adam, learning rate 0.001 |
| Batch size / max epochs | 32 / 60 |
| Regularisation | Dropout + EarlyStopping (patience 8, best weights restored) |

### Learning curves
![Loss curves](figures/loss_curves.png)

Training and validation loss fall together and level off without diverging, so there is no clear overfitting. Early stopping ended training after 22 epochs (SimpleRNN) and 29 epochs (LSTM). The LSTM reached a lower best validation loss (0.00692 vs 0.00727).

### Test results (1961–1983)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Naive (next month = this month) | 13.483 | 17.978 | 0.858 |
| SimpleRNN | 12.417 | 16.626 | 0.878 |
| **LSTM** | **12.248** | **16.268** | **0.883** |

MAE and RMSE are in sunspot-number units.

![Predictions](figures/predictions.png)

![Residuals](figures/residuals.png)

### Interpretation
- **Both recurrent models beat the baseline.** The LSTM lowers MAE by about 9% (13.48 → 12.25) and RMSE by about 10% (17.98 → 16.27). The 11-year input window contains useful information beyond the most recent month.
- **LSTM is the best model on every metric.** With a long 132-step input, the SimpleRNN is more exposed to vanishing gradients, while the LSTM's cell state carries information across many steps. The gap is modest because, for a one-month-ahead forecast, the most recent months still carry most of the signal.
- **The models follow the solar cycle well.** In the test period they track both the rise and fall of cycle 20 (peak around 1968–1970) and the strong cycle 21 (peak around 1979–1980).
- **Predictions are smoother than the real series.** The zoomed plot shows that the LSTM ignores sharp monthly spikes, which are largely random. The naive baseline copies these spikes one month late, which is why its error is higher.
- **Small bias:** the mean LSTM residual is about +1.8, so the model slightly under-predicts on average, mostly at the high peaks of cycle 21. 71.4% of test months are predicted within ±15 sunspots.

### Limitations and next steps
- Forecast further ahead (6–12 months), where long memory matters more and the LSTM's advantage should grow.
- Try stacked or bidirectional LSTMs, GRU cells, and different window lengths.
- Tune hyperparameters and average results across several random seeds for more reliable comparisons.
- Extend the data beyond 1983 with the latest SILSO records.

## 5. Coding

### Repository structure
```
.
├── LSTM_Sunspot_Forecasting.ipynb   # full notebook (runs end-to-end in Google Colab)
├── results.csv                      # test-set metrics
├── figures/                         # plots used in this README
│   ├── eda.png
│   ├── loss_curves.png
│   ├── predictions.png
│   └── residuals.png
└── README.md
```

### How to run
1. Click the **Open in Colab** badge above, or upload the notebook to [Google Colab](https://colab.research.google.com).
2. Choose **Runtime → Run all**. The dataset is downloaded automatically. TensorFlow, scikit-learn, pandas and matplotlib come pre-installed in Colab.
3. Training takes a few minutes on a CPU runtime (faster with a GPU runtime).

### Key code

**Sliding windows**
```python
WINDOW = 132   # 11 years = one solar cycle
def make_windows(series, window=WINDOW):
    X, y = [], []
    for i in range(window, len(series)):
        X.append(series[i-window:i])   # past 132 months
        y.append(series[i])            # next month
    return np.array(X)[..., None], np.array(y)
```

**Model (same builder for SimpleRNN and LSTM)**
```python
def build(cell):
    m = keras.Sequential([
        layers.Input(shape=(WINDOW, 1)),
        cell(64),
        layers.Dropout(0.2),
        layers.Dense(1)
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse', metrics=['mae'])
    return m

rnn  = build(layers.SimpleRNN)
lstm = build(layers.LSTM)
```

**Training with early stopping**
```python
cb = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)]
lstm.fit(X_train, y_train, validation_data=(X_val, y_val),
         epochs=60, batch_size=32, callbacks=cb)
```

### Requirements
`python >= 3.9`, `tensorflow >= 2.12`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`
