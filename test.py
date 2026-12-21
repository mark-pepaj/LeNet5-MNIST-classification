import torch
from sklearn.datasets import fetch_openml
from model import LeNet5

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    X = torch.tensor(X.reshape(-1, 1, 28, 28) / 255.0, dtype=torch.float32)
    y = torch.tensor(y.astype(int),                    dtype=torch.long)

    X_test = X[60000:]
    y_test = y[60000:]

    model = LeNet5()
    model.load_state_dict(torch.load("weights/095pruned_weights.pt", map_location=device))
    model.to(device)

    print(f"testing accuracy: {model.accuracy(X_test, y_test):.4f}")

if __name__ == "__main__":
    main()

