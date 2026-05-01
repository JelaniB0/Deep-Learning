# Author: Jelani Beaugris
# Netid: jb2154
# Aid: 

import torch
import sys

def mean_squared_error(x_input, y_target):

    w0 = torch.load('hw1_files/weight0.pt')
    w1 = torch.load('hw1_files/weight1.pt')
    w2 = torch.load('hw1_files/weight2.pt')
    b0 = torch.load('hw1_files/bias0.pt')
    b1 = torch.load('hw1_files/bias1.pt')
    b2 = torch.load('hw1_files/bias2.pt')

    actualY = torch.load('hw1_files/' + y_target)
    xInput = torch.load('hw1_files/' + x_input)

    # Layer 0 and 1 uses ReLU activation

    for i in range(len([w0, w1, w2])):
        if i == 0:
            predictedY = torch.matmul(xInput, w0.T) + b0
        elif i == 1:
            predictedY = torch.matmul(predictedY, w1.T) + b1
        else:
            predictedY = torch.matmul(predictedY, w2.T) + b2 # .matmul = @

        if i < 2:
            predictedY = torch.relu(predictedY)

    meanSquaredError = torch.mean((predictedY - actualY) ** 2)

    return meanSquaredError

if __name__ == "__main__":
    x_input = sys.argv[1]
    y_target = sys.argv[2]
    mse = mean_squared_error(x_input, y_target)
    print(f'Error is {mse.item():.2f}')




    


