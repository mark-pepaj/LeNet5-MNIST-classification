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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_epochs = 50
    lr = 1e-3
    batch_size = 512
    log_interval = 1
    loss_threshold = 1e-4

    # fetch the MNIST dataset
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    X = torch.tensor(X.reshape(-1, 1, 28, 28) / 255.0, dtype=torch.float32)
    y = torch.tensor(y.astype(int),                    dtype=torch.long)

    X_train, X_val, X_test = X[:50000], X[50000:60000], X[60000:]
    y_train, y_val, y_test = y[:50000], y[50000:60000], y[60000:]
    train_ds = TensorDataset(X_train, y_train)
    
    model   = LeNet5()
    save_path="weights/trained_weights.pt"
    history = model.fit(train_ds=train_ds, X_val=X_val, y_val=y_val, batch_size=batch_size, num_epochs=num_epochs, lr=lr, log_interval=log_interval, loss_threshold=loss_threshold, device=device)

    cm = model.evaluate(X_test, y_test)
    plot_history(history,     save_path="assets/training_graph.png")
    plot_confusion_matrix(cm, save_path="assets/confusion_matrix.png")
    

if __name__ == "__main__":
    main()
