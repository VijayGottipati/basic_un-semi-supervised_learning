# Basic Un-Semi-Supervised Learning

A collection of simple Python scripts demonstrating the three fundamental types of machine learning approaches using the classic Iris dataset.

## 📋 Overview

This repository contains educational examples that showcase the differences between:
- **Supervised Learning** - Learning with labeled data
- **Unsupervised Learning** - Finding patterns without labels
- **Semi-Supervised Learning** - Learning with partially labeled data

All examples use the famous Iris flower dataset and scikit-learn library to demonstrate these core machine learning concepts.

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- scikit-learn
- numpy

### Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/basic_un-semi-supervised_learning.git
cd basic_un-semi-supervised_learning
```

2. Install required dependencies:
```bash
pip install scikit-learn numpy
```

### Running the Examples

Execute each script individually to see the different learning approaches:

```bash
python "Supervised - basic.py"
python "Unsupervised-basic.py"
python "Semi-supervised - basic.py"
```

## 📚 Learning Examples

### 1. Supervised Learning (`Supervised - basic.py`)

**What it does:** Trains a Support Vector Machine (SVM) classifier on labeled Iris data to predict flower species.

**Key concepts:**
- Uses fully labeled training data
- Splits data into training and testing sets
- Evaluates model performance with accuracy metrics

**Expected output:**
```
--- Supervised Learning ---
The model was trained on labeled data to predict flower species.
Accuracy on the test set: 1.00
```

### 2. Unsupervised Learning (`Unsupervised-basic.py`)

**What it does:** Uses K-Means clustering to group Iris flowers into clusters without knowing the true species labels.

**Key concepts:**
- No labeled data used during training
- Discovers hidden patterns and structures
- Groups similar data points together

**Expected output:**
```
--- Unsupervised Learning ---
The model grouped flowers into 3 clusters without any labels.
First 10 flowers' assigned clusters: [1 1 1 1 1 1 1 1 1 1]
First 10 flowers' actual species:    [0 0 0 0 0 0 0 0 0 0]
```

### 3. Semi-Supervised Learning (`Semi-supervised - basic.py`)

**What it does:** Uses Label Propagation to predict labels for the entire dataset using only a small portion of labeled data (10%).

**Key concepts:**
- Combines labeled and unlabeled data
- Propagates labels from known to unknown samples
- Useful when labeling data is expensive or time-consuming

**Expected output:**
```
--- Semi-Supervised Learning ---
The model was given only 15 labeled samples out of 150.
Accuracy after propagating labels: 0.95
```

## 🔍 Understanding the Differences

| Learning Type | Data Requirements | Use Case | Example |
|---------------|-------------------|----------|---------|
| **Supervised** | Fully labeled dataset | Classification, Regression | Email spam detection with labeled emails |
| **Unsupervised** | No labels needed | Pattern discovery, Clustering | Customer segmentation without predefined groups |
| **Semi-Supervised** | Partially labeled data | When labels are scarce/expensive | Medical diagnosis with few expert-labeled cases |

## 🛠️ Technical Details

- **Dataset:** Iris flower dataset (150 samples, 4 features, 3 classes)
- **Algorithms Used:**
  - Supervised: Support Vector Machine (SVM)
  - Unsupervised: K-Means Clustering
  - Semi-Supervised: Label Propagation
- **Libraries:** scikit-learn, numpy

## 📈 Results Summary

- **Supervised Learning:** Achieves 100% accuracy with full labeled data
- **Unsupervised Learning:** Discovers natural groupings without labels
- **Semi-Supervised Learning:** Achieves ~95% accuracy with only 10% labeled data

## 🤝 Contributing

Feel free to fork this repository and submit pull requests for improvements or additional examples!

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🎯 Learning Objectives

After running these examples, you should understand:
- When to use each type of learning approach
- The trade-offs between data requirements and performance
- How semi-supervised learning bridges supervised and unsupervised methods
- Basic implementation patterns in scikit-learn

---

*Perfect for students, beginners, and anyone wanting to understand the fundamentals of machine learning approaches!*
