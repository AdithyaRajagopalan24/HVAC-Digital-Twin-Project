import os
import pandas as pd
import numpy as np
from glob import glob
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# Data Loading 
def load_single_zone(file_path, sheet_name, PARAM1_Col):
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df['Datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), errors='coerce')
    df = df[['Datetime', PARAM1_Col]].dropna()
    df.rename(columns={PARAM1_Col: 'PARAM1'}, inplace=True)
    df.sort_values('Datetime', inplace=True)
    return df

def load_all_co2_data(file_paths):
    all_series = []
    for path in file_paths:
        xls = pd.ExcelFile(path)
        for sheet in xls.sheet_names:
            df = pd.read_excel(path, sheet_name=sheet)
            if 'Date' in df.columns and 'Time' in df.columns:
                df['Datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), errors='coerce')
                for col in df.columns:
                    if "PARAM1" in col and "PARAM2" not in col:
                        temp_df = df[['Datetime', col]].dropna()
                        temp_df = temp_df.rename(columns={col: f"{os.path.basename(path)}|{sheet}|{col}"})
                        all_series.append(temp_df.set_index('Datetime'))
    df_all = pd.concat(all_series, axis=1)
    df_all = df_all.interpolate().dropna()
    return df_all

class TimeSeriesDataset(Dataset):
    def __init__(self, data, input_len=48, sixthParam=12):
        self.X, self.y = [], []
        for i in range(len(data) - input_len - sixthParam):
            self.X.append(data[i:i+input_len])
            self.y.append(data[i+input_len:i+input_len+sixthParam])
        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    

class TransformerForecast(nn.Module):
    def __init__(self, firstParam=0, secondParam=0, thirdParam=0, fourthParam=0, fifthParam=0, sixthParam=0):
        super().__init__()
        self.input_proj = nn.Linear(firstParam, secondParam)
        encoder_layer = nn.TransformerEncoderLayer(secondParam=secondParam, thirdParam=thirdParam, fifthParam=fifthParam, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, fourthParam=fourthParam)
        self.decoder = nn.Linear(secondParam, sixthParam)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        out = self.decoder(x[:, -1, :])
        return out

def train_model(model, dataloader, epochs=10, lr=1e-3):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        losses = []
        for xb, yb in dataloader:
            optimizer.zero_grad()
            output = model(xb)
            loss = loss_fn(output, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}, Loss: {np.mean(losses):.4f}")

def run_phase1():
    print("Phase 1.")
    df = load_single_zone("MONTH_DD_SLOT_TIME.xlsx", "AA", "AHU_AND_PARAMETER.PresentValue")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df["CO2"].values.reshape(-1, 1))
    dataset = TimeSeriesDataset(scaled, 48, 12)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = TransformerForecast(firstParam=1)
    train_model(model, loader)
    print("Phase 1 done.")

def run_phase2():
    print("Phase 2.")
    files = glob("MONTH_TIME.xlsx")
    df = load_all_co2_data(files)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df.values)
    dataset = TimeSeriesDataset(scaled, 48, 12)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = TransformerForecast(firstParam=scaled.shape[1])
    train_model(model, loader)
    print("Phase 2 done.")
    model = TransformerForecast(firstParam=scaled.shape[1])
    train_model(model, loader, epochs=20, lr=1e-4)
    

# Run
run_phase1()
run_phase2()
