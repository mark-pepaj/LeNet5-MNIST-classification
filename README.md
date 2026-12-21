# MNIST Image Classification using LeNet-5

An reproduction of Yann LeCunn's LeNet-5 in PyTorch, trained on MNIST.
I explored this kind of problem in a previous project: [Handwritten Digit Classification Using MLP in PyTorch](https://github.com/mark-pepaj/digits-classification-mlp.git)


## Quick Start
MNIST isn't a very large dataset and by today's standards, LeNet-5 isn't a very large model either.
Therefore, training on a single CUDA enabled GPU takes a rather short amount of time, while training on a CPU takes longer but is still practical.
To see that for yourself, you can easily train the model by following these steps:
1. Clone the repo
- `git clone https://github.com/mark-pepaj/LeNet5-MNIST-classification.git`
- `cd LeNet5-MNIST-classification`
2. Create and activate a python virtual environment
- `python -m venv .venv`
- `source .venv/bin/activate`
- `pip install -r requirements.txt`
3. Train the model
- `python train.py`
4. Test the model and view the confusion matrix
- `python test.py`
5. Some hyper-parameters you can change that have an affect on the outcome of training are the batch size, number of epochs, learning rate, loss threshold, and the data split for the training, validation, and testing sets.

## Dataset and Data Prep
Here the model is trained on MNIST.
For my experiments, the data was split into training, validation, and testing sets

Below is a look at some samples from the dataset.
<p align="center">
  <img src="assets/handwritten_digits.png" alt="handwritten zero" width="600">
</p>

