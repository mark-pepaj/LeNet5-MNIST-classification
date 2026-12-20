import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.utils.prune as prune
from PIL import Image

from sklearn.datasets import fetch_openml
from model import LeNet5
from plot import plot_history, plot_confusion_matrix


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_epochs = 50
    lr = 1e-3
    #lr = 1e-4
    batch_size = 128
    log_interval = 1
    loss_threshold = 1e-4


    # fetch the MNIST dataset
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    X = torch.tensor(X.reshape(-1, 1, 28, 28) / 255.0, dtype=torch.float32)
    y = torch.tensor(y.astype(int),                    dtype=torch.long)

    X_train, X_val, X_test = X[:50000], X[50000:60000], X[60000:]
    y_train, y_val, y_test = y[:50000], y[50000:60000], y[60000:]
    train_ds = TensorDataset(X_train, y_train)


    model = LeNet5()
    model.load_state_dict(torch.load("best_weights.pt", map_location=device))
    model.to(device)
    
    print(f"validation accuracy before pruning: {model.accuracy(X_val, y_val)}")
    print(f"test accuracy before pruning:        {model.accuracy(X_test, y_test)}")
#    layer = model.model[7]
#    prune.l1_unstructured(layer, name="weight", amount=0.99)
#
#    print(f"validation accuracy after pruning:  {model.accuracy(X_val, y_val)}")
#    print(f"test accuracy after pruning:        {model.accuracy(X_test, y_test)}")
#    print((layer.weight == 0).float().mean().item())
#
#    history = model.fit(train_ds=train_ds, X_val=X_val, y_val=y_val, batch_size=batch_size, num_epochs=num_epochs, lr=lr, log_interval=log_interval, loss_threshold=loss_threshold, device=device)
#    print(f"validation accuracy after pruning and retraining:  {model.accuracy(X_val, y_val)}")
#    print(f"test accuracy after pruning and retraining:        {model.accuracy(X_test, y_test)}")


    layers = [(m, "weight") for m in model.modules() if isinstance (m, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=0.95)
    for m, _ in layers:
        kept = (m.weight != 0).sum().item()
        print(f"{m}: {kept}/{m.weight.numel()} weights left")

    print(f"validation accuracy after pruning:  {model.accuracy(X_val, y_val)}")

    history = model.fit(train_ds=train_ds, X_val=X_val, y_val=y_val, batch_size=batch_size, num_epochs=num_epochs, lr=lr, log_interval=log_interval, loss_threshold=loss_threshold, device=device)

    print("test accuracy after pruning and retraining:")
    cm = model.evaluate(X_test, y_test)
    plot_history(history,     save_path="assets/095pruned_training_graph.png")
    plot_confusion_matrix(cm, save_path="assets/095pruned_confusion_matrix.png")


    for m, name in layers:
        prune.remove(m, name)
    torch.save(model.state_dict(), "095pruned_weights.pt")


if __name__ == "__main__":
    main()

