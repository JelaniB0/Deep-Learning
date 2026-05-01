# Author: Jelani Beaugris
# Netid: jb2154

import argparse
import math
import numpy
import random
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from noisifier import Noisifier
import os

# Classifier architecture

class NoisyClassifier(nn.Module):
    """ 
    CNN classifier trained on MNIST images injected with noise by noisifier class. 
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # 1
            nn.Conv2d(1, 32, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace = True),
            nn.Conv2d(32, 32, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2),

            # 2
            nn.Conv2d(32, 64, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True),
            nn.Conv2d(64, 64, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2),

            # 3
            nn.Conv2d(64, 128, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace = True),
        )
        self.classifierHead = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(inplace = True),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )
    
    def forward(self, x):
        return self.classifierHead(self.features(x))

def create_mnist_dataloaders(batch_size,image_size=28,num_workers=4): # provided function to create dataloaders for MNIST dataset. 
    # Ensure images are the correct size and convert them to tensors
    # Map into a range from -1 to 1:  ([0,1] - 0.5)/0.5 -> [-1,1]
    preprocess=transforms.Compose([transforms.Resize(image_size),\
                                    transforms.ToTensor(),\
                                    transforms.Normalize([0.5],[0.5])])

    # Download the dataset into a local mnist_data directory
    train_dataset=MNIST(root="./mnist_data",
                        train=True,
                        download=True,
                        transform=preprocess
                        )
    test_dataset=MNIST(root="./mnist_data",
                        train=False,
                        download=True,
                        transform=preprocess
                        )

    return (DataLoader(train_dataset,batch_size=batch_size,shuffle=True,num_workers=num_workers),
            DataLoader(test_dataset,batch_size=batch_size,shuffle=True,num_workers=num_workers))

def train_classifier(device, batch_size=128, epochs=15):
    train_dataloader, test_dataloader = create_mnist_dataloaders(batch_size=batch_size, image_size=28)
    model = NoisyClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    noisifier = Noisifier(num_steps = 1000) # description recommends 1000. 

    for epoch in range(epochs):
        totalLoss = 0.0
        matches = 0
        model.train()
        total = 0

        for j, (X, Y) in enumerate(train_dataloader):
            X = noisifier.z_at_random(X).to(device)
            optimizer.zero_grad()

            yhat = model(X)
            loss = criterion(yhat, Y.to(device))

            # gradient calcultion from backprop & weight update step.
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                classes = torch.argmax(yhat, dim=1).cpu()
                matches += torch.sum(classes == Y)
                total += Y.size(0)
                totalLoss += loss.item()
        
        scheduler.step()
        epochLoss = totalLoss / total
        print(f"Epoch {epoch} training loss {epochLoss}")
        print(f"Epoch {epoch} accuracy {matches/total}")

    model.eval().cpu()
    # model param saved
    torch.save(model.state_dict(), "noisy_classifier_parameters.pt")
    print("Classifier saved")

# entry point for training classifier

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
    parser.add_argument(
        "--stochastic_depth",
        required=False,
        action='store_true',
        default=False,
        help="Enable stochastic depth.")
    parser.add_argument(
        "--timesteps",
        required=False,
        type=int,
        default=1000,
        help="The timesteps.")
    parser.add_argument(
        "--target_class",
        required=False,
        type=int,
        default=0,
        help="The target class.")
 
    args = parser.parse_args()

    # Seed all of the random number generators for repeatability.
    # Keep in mind though, that some algorithms are nondeterministic, so this
    # doesn't guarantee fully repeatable results.
    torch.manual_seed(args.random_seed)
    random.seed(args.random_seed)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else: 
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # train classifier in case weights don't exist.
    if not os.path.exists("noisy_classifier_parameters.pt"):
        print("training classifier")
        train_classifier(device)

    denoiser = torch.load("denoiser_unet.pkl", weights_only=False)
    denoiser.eval()
    denoiser.to(device)

    # loading trained classifier
    classifier = NoisyClassifier()
    classifier.load_state_dict(torch.load("noisy_classifier_parameters.pt", map_location="cpu"))
    classifier.to(device)
    classifier.eval()
 
    noisifier = Noisifier(num_steps=args.timesteps).to(device)

    # batch with noise
    z=torch.randn((32, 1, 28, 28), device=device)
    indices = list(range(args.timesteps))[::-1]

    scale = 3.0 # small = weak guidance, large = strong guidance, incoherent images. may have to change

    for t in indices:
        t_batch = torch.full((z.size(0),), t, device=device, dtype=torch.long)
        with torch.no_grad():
            noise_estimate = denoiser(z, t_batch)

            mean, var = noisifier.sample(z.to(device), t_batch.to(device), noise_estimate.to(device))
            print(f"Step {t}")

        if t > 0:
            z_in = mean.detach().requires_grad_(True)
            classifier.zero_grad()

            logits = classifier(z_in)
            log_probs = torch.log_softmax(logits, dim=1)

            # backwards through target class log prob
            non_target_mask = torch.ones(10, device=device)
            non_target_mask[args.target_class] = 0.0
            guidance_loss = (log_probs[:, args.target_class].sum()- (log_probs * non_target_mask).sum(dim=1).mean())
            guidance_loss.backward()

            guidance = z_in.grad
            guided_mean = mean + scale * torch.sqrt(var) * guidance


            noise = torch.randn_like(z)
            z = guided_mean + torch.sqrt(var) * noise
        else:
            x = (mean + 1.0)/2.0
            with torch.no_grad():
                class_outputs = classifier(mean)
                classes = torch.argmax(class_outputs, dim=1).cpu()
                print(f"Final class predictions: {classes}")

    # Find the "best" representative
    best_idx = torch.argmax(class_outputs[:,args.target_class])
    print(class_outputs[:,args.target_class])
    print(f"Best index is {best_idx} is p = {class_outputs[:,args.target_class][best_idx]}")

    for i in range(32):
        x[i].clamp_(0., 1.)
        x[i] = 255 * x[i]
        Image.fromarray(x[i].reshape((28, 28)).cpu().numpy().astype(numpy.uint8)).save(f"denoised_target_{args.target_class}_digit_{i}.png")
        if i == best_idx:
            Image.fromarray(x[i].reshape((28, 28)).cpu().numpy().astype(numpy.uint8)).save(f"best_denoised_target_{args.target_class}.png")
                




