# Cat Image Classification using Deep Neural Networks

This repository contains an implementation of a binary classification pipeline using Deep Neural Networks to distinguish between cat and non-cat images. 
\The project demonstrates the manual construction of forward propagation, backward propagation, and gradient descent using NumPy.

---

## Project Overview

The primary objective is to build a model that can take a  image as input and correctly predict whether it contains a cat. The code provides two different architectures for comparison:

1. **A 2-Layer Neural Network**: A simpler model with one hidden layer.
2. **An L-Layer Deep Neural Network**: A modular architecture that can support any number of hidden layers.

## Model Architectures

### 1. 2-Layer Neural Network

* **Structure**: INPUT -> LINEAR -> RELU -> LINEAR -> SIGMOID
* **Input Layer**: 12,288 features (64 x 64 x 3 pixels).
* **Hidden Layer**: 7 neurons with ReLU activation.
* **Output Layer**: 1 neuron with Sigmoid activation.

### 2. L-Layer Deep Neural Network

* **Structure**: [LINEAR -> RELU]  (L-1) -> LINEAR -> SIGMOID
* **Input Layer**: 12,288 features.
* **Hidden Layers**: Customizable dimensions (default: 20, 7, 5).
* **Output Layer**: 1 neuron with Sigmoid activation.

---

## Prerequisites

The following Python libraries are required to run the code:

* **NumPy**: For vectorized numerical computations.
* **Matplotlib**: For plotting cost functions and displaying images.
* **H5py**: To interact with the dataset stored in H5 files.
* **Scipy / Pillow**: For image processing and manipulation.

Additionally, the code requires the following local utility files (provided in the environment):

* `dnn_app_utils_v3.py`: Contains helper functions for initialization and forward/backward steps.
* `public_tests.py`: Contains unit tests to validate the model implementation.

---

## Data Preprocessing

To prepare the image data for the neural network, the following steps are performed:

* **Flattening**: The 3D image arrays  are reshaped into 1D vectors .
* **Normalization**: Pixel values are scaled from the range  to  by dividing by 255.

---

## Implementation Details

The training process follows the standard Deep Learning workflow:

1. **Initialize Parameters**: Weights are initialized using a small random scale to avoid symmetry; biases are initialized to zero.
2. **Forward Propagation**: Computes the linear transformation and applies activations (ReLU for hidden layers, Sigmoid for the output layer).
3. **Compute Cost**: Uses the Cross-Entropy loss function to measure prediction error.
4. **Backward Propagation**: Calculates gradients of the cost function with respect to weights and biases (, ).
5. **Update Parameters**: Updates the weights and biases using Gradient Descent.
6. **Prediction**: Uses the trained parameters to classify new images.

---

## Usage and Testing

### Training the Model

To train the model, execute the `L_layer_model` function with your training data and desired hyperparameters (learning rate and number of iterations).

### Testing Your Own Image

You can test the model on personal images by following these steps:

1. Place an image in the `images/` directory.
2. Assign the filename to the `my_image` variable.
3. Run the script to see the model's prediction and the resized image.
