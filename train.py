import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image

from sklearn.datasets import fetch_openml
from model import LeNet5
from plot import plot_history, plot_confusion_matrix

def main():
    # fetch the MNIST dataset
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    X = torch.tensor(X.reshape(-1, 1, 28, 28) / 255.0, dtype=torch.float32)
    y = torch.tensor(y.astype(int),                    dtype=torch.long)

    X_train, X_val, X_test = X[:20000], X[20000:45000], X[45000:]
    y_train, y_val, y_test = y[:20000], y[20000:45000], y[45000:]
    
    #print(X_train.shape)

    num_epochs = 1000
    lr = 1e-3
    batch_size = 32
    log_interval = 10
    loss_threshold = 1e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds     = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = LeNet5()
    history = model.fit(train_ds=train_ds, X_val=X_val, y_val=y_val, batch_size=batch_size, num_epochs=num_epochs, lr=lr, log_interval=log_interval, loss_threshold=loss_threshold, device=device)

    cm = model.evaluate(X_test, y_test)
    plot_history(history    , save_path="assets/training_graph.png")
    plot_confusion_matrix(cm, save_path="assets/confusion_matrix.png")

     

if __name__ == "__main__":
    main()
