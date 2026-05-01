# Author: Jelani Beaugris
# Netid: jb2154

import argparse
import numpy

import json

import torch
import torchvision.models as models
from torchvision import transforms

from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dnn",
        required=False,
        type=str,
        default='convnext',
        choices=['convnext', 'alexnet', 'swin'],
        help="Model to use for feature extraction.")
    parser.add_argument(
        "--image",
        required=True,
        type=str,
        default=None,
        help="Path to an image file for feature extraction.")
    parser.add_argument(
        "--classname",
        required=False,
        type=str,
        default=None,
        help="Name of the class whose saliency map we want to save. Top 3 features if None.")
    parser.add_argument(
        "--output",
        required=True,
        type=str,
        default=None,
        help="Path to save the extracted features.")

    with open('net_classids.json', "r") as f:
        class_locations = json.load(f)

    args = parser.parse_args()

    test_image = Image.open(args.image)

    # The image must be preprocessed as the model expects
    # PyTorch has builtin transformations for datasets.
    # That would be better than this hardcoded function, but this is simpler for an example.
    # See: https://docs.pytorch.org/vision/main/models.html
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        # Convert from PIL that has channels last
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # ConvNeXt expects (Batch, Channels, Height, Width), so add a batch dimension with unsqueeze.
    input_data = transform(test_image).unsqueeze(0).requires_grad_(True)

    # Grab the desired pretrained model.
    if args.dnn == 'convnext':
        model = models.convnext_tiny(weights="DEFAULT")
    elif args.dnn == 'alexnet':
        model = models.alexnet(weights="DEFAULT")
    elif args.dnn == 'swin':
        model = models.swin_t(weights="DEFAULT")
    # Make sure that we are in evaluation mode.
    model.eval()

    for param in model.parameters(): # gradient not need, turned off for all parameters to save memory and computations.
        param.requires_grad = False
    
    if args.classname is not None: # providing class name using net class id json
    
        output = model(input_data)
        classIdx = int(class_locations[args.classname])

        #backprop with .backward(), utilizing human readable word to number representation lookup table for NN model. 
        output[0, classIdx].backward()

        saliency = input_data.grad.data
        saliency = saliency.squeeze()
        saliency = saliency.abs()
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())
        saliency = (saliency * 255).byte().permute(1, 2, 0).numpy()
        saliencyImage = Image.fromarray(saliency)

    else: # policy class not utilizing net class ids. 
        featureMaps = model.features(input_data)  
        channelAct = featureMaps.abs().sum(dim=(0, 2, 3))
        top3 = channelAct.topk(3).indices  

        channels = []
        for idx in top3:
            input_data.grad = None
            featureMaps = model.features(input_data)
            featureMaps[0, idx].sum().backward(retain_graph=True)
            grad = input_data.grad.data.squeeze().abs()
            grad = grad.mean(dim=0)
            grad = (grad - grad.min()) / (grad.max() - grad.min())
            channels.append((grad * 255).byte().numpy())

        saliency = numpy.stack(channels, axis=2)
        saliencyImage = Image.fromarray(saliency) 

    # image outputs
    original = transforms.Resize((224, 224))(test_image)
    original.save(f'{args.output}_original.png')
    saliencyImage.save(f'{args.output}_saliency.png') 

    originalArray = numpy.array(original)
    combined = numpy.clip(originalArray.astype(int) + saliency, 0, 255).astype(numpy.uint8)  
    Image.fromarray(combined).save(f'{args.output}_combined.png')
    



