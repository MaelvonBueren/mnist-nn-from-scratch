# Neural Network from Scratch (MNIST)

Implementation of a fully connected neural network using **NumPy**, trained to classify MNIST handwritten digits from CSV format.  

## Features
- Forward + Backpropagation with ReLU and Softmax
- One-hot encoded labels
- Accuracy evaluation on a dev split
- From-scratch implementation without ML libraries

## Setup
python3 -m venv .venv  
source .venv/bin/activate  
pip install -r requirements.txt  

## Usage
Place your `train.csv` file in this folder (not included in repo).  
Then run:  
python mnist_nn.py  

## Example Output
epoch: 500  acc: 0.9232  
Accuracy: 0.9241  (9241/10000)  

## Related Work
This project was part of my **Matura Thesis** on handwritten digit recognition.  
[Read the thesis (PDF)](https://github.com/MaelvonBueren/matura-thesis/blob/main/HandwrittenDigitRecognition.pdf)
