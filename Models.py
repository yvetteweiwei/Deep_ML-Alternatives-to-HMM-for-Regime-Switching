'''
Created on Aug. 26, 2025

@author: zhaok
'''
'''
We’ll:

Connect to FRED.

Pull some standard regime-sensitive series.

Align, clean, transform into sequences.

📈 Typical Regime-Sensitive Macro/Finance Variables

Yield curve slope = 10Y Treasury – 3M Treasury (T10Y3M)

Credit spread = BAA corporate bond yield – 10Y Treasury (BAA10Y)

Stock returns = S&P 500 (SP500)

Unemployment rate (UNRATE)

These cover financial + real economy signals.

What this does:
Pulls 4 macro/finance indicators from FRED.

Computes returns for equities.

Normalizes series (z-score).

Converts into rolling 24-month sequences → perfect input for DMM / Switching RNN.
pip install pandas-datareader
'''
import yfinance as yf
import pandas as pd
import numpy as np
from pandas_datareader import data as pdr
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import json
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_recall_curve, roc_curve
)
from sklearn.model_selection import train_test_split
# -----------------------------
# 1. Prepare data. Download from FRED & Yahoo
# -----------------------------
start = datetime.datetime(1970, 1, 1)
end = datetime.datetime.today()

series = {
    "T10Y3M": "YieldCurveSlope",
    "BAA10Y": "CreditSpread",
    "A191RL1Q225SBEA": "RealGDP_yoyGrowth",
  #  "SP500": "SP500",
    "UNRATE": "Unemployment",
    "USREC": "Recession"
}

df = pd.DataFrame()
for fred_code, name in series.items():
    df[name] = pdr.DataReader(fred_code, "fred", start, end)

# -----------------------------
# 2. Resample to Quarterly
# -----------------------------
df_q = pd.DataFrame()

# end-of-quarter levels
for col in ["YieldCurveSlope", "CreditSpread", "RealGDP_yoyGrowth","Unemployment"]:
    df_q[col] = df[col].resample("Q").last()

'''
# quarterly log returns for S&P500
# df_q["SP500_Returns"] = np.log(df["SP500"].resample("Q").last() /
#                                df["SP500"].resample("Q").first())
sp500 = yf.download("^GSPC", start=start, end=end, interval="1mo")['Close'].shift(-1)
df_q["SP500_Returns"] = np.log(sp500.resample("Q").last() /
                               sp500.resample("Q").first())
'''                               
                               
# recession indicator = max within quarter
df_q["Recession"] = df["Recession"].resample("Q").max()

# drop missing values (early periods)
df_q = df_q.dropna()

# -----------------------------
# 3. Normalize features
# -----------------------------
features = ["YieldCurveSlope", "CreditSpread", "RealGDP_yoyGrowth", "Unemployment"]
# Drop future-dated rows
df_q = df_q[df_q.index <= end]
df_norm = df_q.copy()
df_norm[features] = (df_q[features] - df_q[features].mean()) / df_q[features].std()

# -----------------------------
# 4. Make sequences (quarterly)
# -----------------------------
def make_sequences(data, labels, seq_len=8):
    """
    Make rolling sequences for quarterly data
    e.g. seq_len=8 = 2 years of history
    """
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data.iloc[i:i+seq_len].values)
        y.append(labels.iloc[i+seq_len-1])
    return np.array(X), np.array(y)

X, y = make_sequences(df_norm[features], df_norm["Recession"], seq_len=8)

print("Quarterly data shape:", X.shape)  # (samples, seq_len=8, features=4)
print("Labels shape:", y.shape)
print("Recession balance:", np.bincount(y.astype('int')))




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_dim, seq_len = X.shape[2], X.shape[1]

class RNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_classes=2):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc(h[-1])

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, num_heads=2, num_classes=2):
        super().__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        self.fc = nn.Linear(input_dim, num_classes)
    def forward(self, x):
        out = self.transformer(x)
        return self.fc(out[:, -1, :])

class HMM_Like(nn.Module):
    """Toy HMM-like: linear proj to latent states"""
    def __init__(self, input_dim, num_states=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_states)
    def forward(self, x):
        return self.fc(x[:, -1, :])

class SwitchingRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_states=2):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.state_fc = nn.Linear(hidden_dim, num_states)
    def forward(self, x):
        _, h = self.rnn(x)
        return self.state_fc(h[-1])

class DeepMarkovModel(nn.Module):
    def __init__(self, input_dim, latent_dim=16, num_classes=2):
        super().__init__()
        self.rnn = nn.GRU(input_dim, latent_dim, batch_first=True)
        self.fc_mu = nn.Linear(latent_dim, num_classes)
    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc_mu(h[-1])

class NeuralSLDS(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_states=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_states)
    def forward(self, x):
        out = torch.relu(self.fc1(x[:, -1, :]))
        return self.fc2(out)
    
models = {
    "RNNClassifier": RNNClassifier(input_dim),
    "LSTMClassifier": LSTMClassifier(input_dim),
    "TransformerClassifier": TransformerClassifier(input_dim),
    "HMM_Like": HMM_Like(input_dim),
    "SwitchingRNN": SwitchingRNN(input_dim),
    "DeepMarkovModel": DeepMarkovModel(input_dim),
    "NeuralSLDS": NeuralSLDS(input_dim),
}
# ============================================================
# 3.  Train/Test Split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
    )

# ============================================================
# 4. Training + Evaluation
# ============================================================
def evaluate_model(model, name, X_train, y_train, X_test, y_test, epochs=5):
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # training loop
    for ep in range(epochs):
        opt.zero_grad()
        out = model(X_train_t)
        loss = loss_fn(out, y_train_t)
        loss.backward()
        opt.step()
        
    final_loss = loss.item()  # store final training loss

    # evaluation
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(X_test_t), dim=1)[:, 1].cpu().numpy()
        preds = (probs > 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"{name}:  Loss={final_loss:.4f}, Acc={acc:.3f}, F1={f1:.3f}, ROC-AUC={auc:.3f}")

    # PR curve
    prec, rec, _ = precision_recall_curve(y_test, probs)
    plt.figure(1)
    plt.plot(rec, prec, label=f"{name}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.figure(2)
    plt.plot(fpr, tpr, label=f"{name}")

    return {"Loss":final_loss, "accuracy": acc, "f1": f1, "roc_auc": auc}

# ============================================================
# 5. Run all models
# ============================================================

results = {}
for name, model in models.items():
    metrics = evaluate_model(model, name, X_train, y_train, X_test, y_test)
    results[name] = metrics

# # finalize PR curve
# plt.figure(1)
# plt.xlabel("Recall")
# plt.ylabel("Precision")
# plt.title("Precision–Recall Curve")
# plt.legend()
# plt.show()
#
# # finalize ROC curve
# plt.figure(2)
# plt.plot([0,1], [0,1], "k--")  # baseline
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.title("ROC Curve")
# plt.legend()
# plt.show()

# ============================================================
# 6. Save results to CSV
# ============================================================

results_df = pd.DataFrame(results).T
results_df.to_csv("regime_model_metrics_epochs=5.csv")
print("✅ Metrics saved")