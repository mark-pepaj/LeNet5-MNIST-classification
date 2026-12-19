import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image

from sklearn.datasets import fetch_openml
from model import CNN

def main():
    # fetch the MNIST dataset
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    X = torch.tensor(X.reshape(-1, 1, 28, 28) / 255.0, dtype=torch.float32)
    y = torch.tensor(y.astype(int),                    dtype=torch.long)
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    
    print(X_train.shape)

    batch_size = 64
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test,  y_test),  batch_size=1000)

    model = CNN()
    
    num_epochs = 1
    for epoch in range(num_epochs):
        for xb, yb in train_loader:
            out = model(xb)



if __name__ == "__main__":
    main()
