# MNIST Image Classification using LeNet-5

## Overview
A reproduction of Yann LeCunn's LeNet-5 in PyTorch, trained on MNIST.
I explored this kind of problem in a previous project: [Handwritten Digit Classification Using MLP in PyTorch](https://github.com/mark-pepaj/digits-classification-mlp.git) where I used an MLP to classify handwritten digits of size (8x8) pixels.
A model with a single hidden layer with 16 neurons is able to learn to classify the images with a high accuracy.
In this project I implemented the LeNet-5 architecture in Python and use batch learning to train the model on the MNIST dataset.
The model is trained using a CUDA enabled GPU.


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


## Data and Preperation
MNIST is a dataset of 70000 handwritten digits (0-9) of size 28x28 pixels.

<p align="center">
  <img src="assets/handwritten_digits.png" alt="handwritten zero" width="600">
</p>

The data was split into a training with 50000 samples, validation set with 10000 samples, and testing set with 10000 samples.


## The Model
The LeNet5 architecture is a convolutional neural network (CNN) designed by Yann LeCunn.
It takes images of size (28x28) and contains two convolutional layers: the first with six (5x5) kernels and the second with sixteen (5x5) kernels.
Both convolutional layers are followed by the hyperbolic tangent activation function and then average pooling.
Following that is the fully connected part of the network.
This consists of two fully connected layers with 120 and 84 neurons respectively, where each layer is followed by a hyperbolic tangent activation function; the output layer contains 10 neurons for the ten digits (0-9).


## Training and Results
For all experiments a learning rate of 1e-3 was used with cosine annealing to slowly reduce the learning rate during training.
Training was done on an RTX 3060 12GB.

Results from experiments:
- Trial 1 -- Epochs: 20 | Batches: 1   | Testing Accuracy: 99.22
- Trial 2 -- Epochs: 20 | Batches: 8   | Testing Accuracy: 99.01
- Trial 3 -- Epochs: 50 | Batches: 16  | Testing Accuracy: 98.95
- Trial 4 -- Epochs: 50 | Batches: 32  | Testing Accuracy: 99.01
- Trial 5 -- Epochs: 50 | Batches: 64  | Testing Accuracy: 98.94
- Trial 6 -- Epochs: 50 | Batches: 128 | Testing Accuracy: 98.93
- Trial 7 -- Epochs: 50 | Batches: 256 | Testing Accuracy: 98.70
- Trial 8 -- Epochs: 50 | Batches: 512 | Testing Accuracy: 98.64

To replicate Yann LeCunn's results with the model, I first trained the model without batch learning and achieved an accuracy of 99.22%

Then to speed up training I trained the model with batch learning using mini batch sizes 8, 16, 32, 64, 128, 256, and 512.
As the number of batches increases to 128 the accuracy seems to float around 98.9%. However, when the number of batches becomes large, the accuracy begins to drop below 98.7%.

Below is a screenshot taken from the training log where batch learning was not used:
<p align="center">
  <img src="assets/training_log.png" alt="training log" height="500" width="700">
</p>

See a graph of the training/validation loss and accuracy during training.
It can be seen from the graph that the accuracy increases quickly in the early iterations, then settles out and slowly climbs to a higher accuracy. 
<p align="center">
  <img src="assets/training_graph.png" alt="training graph" height="500" width="700">
</p>

See here the confusion matrix of the model's predictions on the testing set.
The model confuses very few classes for each other, which is to be expected since it achieved such a high testing accuracy. 
<p align="center">
  <img src="assets/confusion_matrix.png" alt="confusion matrix" height="500" width="700">
</p>


## Conclusions
CNNs are great tools for working with images as they reduce the number of parameters needed and can accurately learn to classify images.
While the images here are only 28x28 pixels, the results still show that the model is able to efficiently train and accurately classify handwritten digits.
Moreover, LeNet-5 is an early iteration of a CNN model, designed by Yann LeCun.
Today, there are several CNN models that show great performance for classifying various image datasets.
