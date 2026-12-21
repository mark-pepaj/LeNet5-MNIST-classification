import numpy as np
import torch
from sklearn.datasets import fetch_openml
from PIL import Image
import matplotlib.pyplot as plt


def show(digit, save_path):
    img = Image.fromarray(digit.reshape(28, 28).astype(np.uint8))
    img.resize((160, 160), Image.Resampling.NEAREST).save(save_path)

def save_digit_samples(X, y, path="assets/handwritten_digits.png"):
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.8), facecolor="black")
    for digit, ax in enumerate(axes.flat):
        idx = np.flatnonzero(y == digit)[0]   # first example of this digit
        ax.imshow(X[idx].reshape(28, 28), cmap="gray", vmin=0, vmax=16, interpolation="nearest")
        ax.set_title(str(digit), color="white")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="black")
    plt.close(fig)


def main():
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    save_digit_samples(X, y, path="assets/handwritten_digits.png")
    


if __name__ == "__main__":
    main()
