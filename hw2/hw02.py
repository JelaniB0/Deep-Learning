# Author: Jelani Beaugris
# Netid: jb2154
# Aid: Provided code from assignment files, made some edits to code myself

import argparse
import os
import numpy as np
import random
from PIL import Image
import torch

import mnist_util


class Linear(torch.nn.Module):
    """A linear neural network."""

    def __init__(self, nonlinearity = torch.nn.ReLU, classes=10): # mess around with NN size and nonlinearity to see better results
        super(Linear, self).__init__()
        self.net = torch.nn.Sequential(
                torch.nn.Flatten(),
                torch.nn.Linear(28*28, 1024),
                nonlinearity(),
                torch.nn.Linear(1024, 64),
                nonlinearity(),
                torch.nn.Linear(64, classes)
                )
        self.decision = torch.nn.Softmax(dim=1)

        torch.nn.init.kaiming_normal_(self.net[1].weight.data, nonlinearity="relu")
        torch.nn.init.kaiming_normal_(self.net[3].weight.data, nonlinearity="relu")

    def forward(self, x):
        """Forward through the network."""
        y_hat = self.decision(self.net(x))
        return y_hat


def preprocess(images, order, device):
    # Normalize and then add a batch dimension
    # This will be required for convolutions, although it doesn't matter for the linear network.
    preprocessed = torch.tensor(images[order]).float()
    # Convert to 0 mean and unit variance
    var, mean = torch.var_mean(preprocessed)
    preprocessed = (preprocessed - mean) / var

    # Pad 2 on every side, changing the 28x28 to 32x32
    #preprocessed = torch.nn.functional.pad(preprocessed, pad=(2,2,2,2))
    # Add a channel dimension
    return preprocessed.reshape((-1, 1, 28, 28)).to(device)

def train_and_eval(X_data, Y_data, total_classes, device, epochs=5, batch_size=32, subset_fraction=0.67):
    n = X_data.shape[0]

    # 2/3 subset contributed to training
    train_size = int(n*subset_fraction)
    train_indices = np.random.choice(n, size=train_size, replace=False)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train_indices] = True

    # X_data = X_data[train_mask]
    # Y_data = Y_data[train_mask]

    X_train = preprocess(X_data, np.where(train_mask)[0], device)
    Y_train = torch.tensor(Y_data[train_mask]).long().to(device)

    X_all = preprocess(X_data, np.arange(n), device)
    Y_all = torch.tensor(Y_data).long().to(device)

    model = Linear(classes=total_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    criterion = torch.nn.CrossEntropyLoss()

    batches = int(np.ceil(X_train.shape[0]/float(batch_size)))

    for epoch in range(epochs):
        model.train()
        for batch in range(batches):
            begin = batch*batch_size
            end = (batch+1)*batch_size

            X_batch = X_train[begin:end]
            Y_batch = Y_train[begin:end]

            optimizer.zero_grad()

            y_hat = model(X_batch)
            loss = criterion(y_hat, Y_batch)

            loss.backward()
            optimizer.step()

    # Evaluate the model on the test set, finding misclassified indices
    model.eval()
    test_batch_size = 1000
    failedIndices = []
    with torch.no_grad():
        for batch in range(int(np.ceil(n/float(test_batch_size)))):
            begin = batch*test_batch_size
            end = (batch+1)*test_batch_size

            X_batch = X_all[begin:end]
            Y_batch = Y_all[begin:end]

            y_hat = model(X_batch)
            classes = torch.argmax(y_hat, dim=1)
            failedIndices.append([begin + idx for idx in torch.where(classes != Y_batch)])

    return failedIndices

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        required=True,
        help="gzip file with mnist data.")
    parser.add_argument(
        "--labels",
        required=True,
        help="gzip file with mnist labels.")
    parser.add_argument( # suggestion - helpful to run multiple times and combine results to get a better picture of which examples are hard
    "--runs",
    required=False,
    type=int,
    default=200,
    help="Number of runs to perform.")
    parser.add_argument(
        "--epochs",
        required=False,
        type=int,
        default=15,
        help="Number of epochs to train.")
    parser.add_argument(
        "--batch_size",
        required=False,
        type=int,
        default=32,
        help="The batch size.")
    parser.add_argument(
        "--random_seed",
        required=False,
        type=int,
        default=112,
        help="The random seed.")
    parser.add_argument(
        "--device",
        required=False,
        type=str,
        default=None,
        help="Override the automatically determined device (cuda or cpu).")

    args = parser.parse_args()

    # Seed all of the random number generators for repeatability.
    # Keep in mind though, that some algorithms are nondeterministic, so this
    # doesn't guarantee fully repeatable results.
    np.random.default_rng(args.random_seed)
    torch.manual_seed(args.random_seed)
    random.seed(args.random_seed)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    print("Loading data")
    X_train_digits = (mnist_util.load_mnist_ubyte(args.data)/255)
    Y_train_digits = mnist_util.load_mnist_labels(args.labels)

    # print(f"Data shape: {X_train_digits.shape}")
    # print(f"Labels shape: {Y_train_digits.shape}")

    unique_classes = np.unique(Y_train_digits)
    total_classes = len(unique_classes)
    # Make sure the first class is 0
    if min(unique_classes) != 0:
        Y_train_digits = Y_train_digits.copy() - min(unique_classes)
    
    n = X_train_digits.shape[0]
    failures = np.zeros(n, dtype=int)

    for run in range(args.runs):
        # print(f"Run {run + 1}/{args.runs}")
        failed_indices = train_and_eval(X_train_digits, Y_train_digits, total_classes, device, epochs=args.epochs, batch_size=args.batch_size)
        for indices in failed_indices:
            failures[indices] += 1

    
    failure_rate = failures / args.runs
    top_indices = sorted(np.where(failure_rate > 0.55)[0].tolist())
    print(", ".join(map(str, top_indices)))

    # sanity check & debugging
    # evil_twins = {2, 3, 12, 19, 35, 50, 61, 66, 85, 101, 129, 138, 147, 157, 163}
    # predicted = set(sorted(top_indices))

    # correct = predicted & evil_twins
    # missed = evil_twins - predicted
    # false_positives = predicted - evil_twins

    # print(f"Correct: {len(correct)} {sorted(correct)}")
    # print(f"Missed: {len(missed)} {sorted(missed)}")
    # print(f"False positives: {len(false_positives)} {sorted(false_positives)}")
    # print(f"Total errors: {len(missed) + len(false_positives)}")

    # always classify 103, ask why later. 
