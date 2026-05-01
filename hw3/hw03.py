# Author: Jelani Beaugris
# Netid: jb2154

import numpy
import torch
from PIL import Image
import sys

def predict_image(image_path):
    # load weights (0 - 2 weights of conv layer, 3 - 4 weights of linear layer)
    w0 = torch.load('weight0.pt')
    w1 = torch.load('weight1.pt')
    w2 = torch.load('weight2.pt')
    w3 = torch.load('weight3.pt')
    w4 = torch.load('weight4.pt')

    # load biases (0 - 2 biases of conv layer, 3 - 4 biases of linear layer)
    b0 = torch.load('bias0.pt')
    b1 = torch.load('bias1.pt')
    b2 = torch.load('bias2.pt')
    b3 = torch.load('bias3.pt')
    b4 = torch.load('bias4.pt')  

    # conv layer 1
    output = emulateConv(image_path, w0, b0, stride=2)
    output = torch.relu(output)

    # conv layer 2
    output = emulateConv(output, w1, b1, stride=2)
    output = torch.relu(output)

    # conv layer 3
    output = emulateConv(output, w2, b2, stride=2)
    output = torch.relu(output)

    # flatten output to 2D for linear layers
    output = output.flatten()

    # linear layer 1
    output = torch.matmul(output, w3.T) + b3

    # linear layer 2
    output = torch.matmul(output, w4.T) + b4

    # softmax to get probabilities
    probabilities = torch.softmax(output, dim=0)
    predicted_label = torch.argmax(probabilities).item()
    predicted_probability = probabilities[predicted_label].item()
    return predicted_label, predicted_probability

# no padding included in calculations b.c. padding = 0 for all conv layers.
def emulateConv(X, weight, bias, stride):
    output_channels, input_channels, kernelHeight, kernelWidth = weight.shape
    _, inputHeight, inputWidth = X.shape

    outputHeight = (inputHeight - kernelHeight) // stride + 1
    outputWidth = (inputWidth - kernelWidth) // stride + 1

    output = torch.zeros((output_channels, outputHeight, outputWidth))

    for channel in range(output_channels):
        for i in range(outputHeight):
            for j in range(outputWidth):
                row, col = i * stride, j * stride
                windowPatch = X[:, row:row+kernelHeight, col:col+kernelWidth]
                output[channel, i, j] = torch.sum(windowPatch * weight[channel]) + bias[channel]
    
    return output

if __name__ == "__main__":
    X = torch.tensor(numpy.array(Image.open(sys.argv[1]))/255).view(1, 28, 28).float()
    predicted_label, probability = predict_image(X)
    print(f"Prediction is {predicted_label} with confidence {probability:.6f}")



