# MNIST Digit Classifier

A clean PyTorch implementation of a neural network that learns to recognize handwritten digits.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

A straightforward implementation that trains a neural network to identify digits (0-9) from the MNIST dataset. Good for learning deep learning fundamentals.

## Quick Start

**Install dependencies:**
```bash
pip install torch torchvision
```

**Run the training:**
```bash
python mnist_classifier.py
```

That's it! The model will train itself and show you the results.

## Architecture

The neural network uses a straightforward feedforward design:

```
Input (784) → Dense (512) → ReLU → Dense (512) → ReLU → Output (10)
```

**Configuration:**
- **Optimizer:** Adam with learning rate 0.001
- **Loss:** Cross-Entropy
- **Batch Size:** 32
- **Training Epochs:** 5

## Expected Results

After 5 epochs, you'll see something like:

```
Epoch 1/5 | Train Acc: 0.9145 | Valid Acc: 0.9532
Epoch 2/5 | Train Acc: 0.9621 | Valid Acc: 0.9687
Epoch 3/5 | Train Acc: 0.9742 | Valid Acc: 0.9731
Epoch 4/5 | Train Acc: 0.9801 | Valid Acc: 0.9754
Epoch 5/5 | Train Acc: 0.9843 | Valid Acc: 0.9782
```

**Typical accuracy:** ~97-98% on the validation set

## Features

- Automatic GPU detection and usage
- Clean, readable code structure
- Training and validation loops
- Sample prediction demonstration
- Auto-downloads MNIST dataset

## Use Cases

- Learning PyTorch fundamentals
- Understanding neural network training loops
- First deep learning project
- Teaching material for ML courses

## Future Improvements

Want to make this even better? Try:

- 🎨 Add a visualization of predictions
- 📈 Implement TensorBoard logging
- 💾 Save model checkpoints
- 🔄 Add data augmentation
- 🏆 Try convolutional layers (CNN)
- 📊 Plot training curves
- ⚡ Experiment with different architectures

## 📁 Project Structure

```
mnist-classifier/
│
├── mnist_classifier.py    # Main training script
├── data/                  # MNIST dataset (auto-downloaded)
└── README.md             # You are here!
```

## License

MIT License - Free to use for learning and experimentation.

## Credits

**Dataset:** MNIST by Yann LeCun, Corinna Cortes, and Christopher J.C. Burges  
**Framework:** PyTorch by Meta AI

---

Questions or improvements? Feel free to open an issue or submit a PR.