# MNIST Image Classification using LeNet-5

An reproduction of Yann LeCunn's LeNet-5 in PyTorch, trained on MNIST.

## Quick Start
As mentioned, LeNet-5 is not a huge model and MNIST isn't a large dataset and training (using a CUDA enabled GPU) takes a rather short amonut of time.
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


