# CIFAR-10 CNN

This project is a PyTorch implementation for classifying CIFAR-10 images. The repository contains three different CNN architectures implemented in Jupyter notebooks and trained on 10 image classes.

## Contents

- Load and preprocess the CIFAR-10 dataset.
- Build three CNN models with different convolution, pooling, and residual-style connections.
- Train the models using `CrossEntropyLoss` and SGD.
- Evaluate model accuracy on the test set.
- Visualize results and model predictions.

## Dataset

Each CIFAR-10 image has a size of `3 x 32 x 32` and belongs to one of these 10 classes:

`plane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`

The dataset is downloaded automatically by `torchvision.datasets.CIFAR10` into the `./data` directory when a notebook is run.

## Models

### Model 1

This model uses multiple `3 x 3` convolution blocks, `torch.cat()` tensor connections, and two fully connected layers at the end of the network.

![Model 1 architecture](../assets/model1.jpg)

### Model 2

This model uses `5 x 5` convolution blocks, residual-style connections, and one fully connected output layer.

![Model 2 architecture](../assets/model2.jpg)

### Model 3

This model combines `3 x 3` and `5 x 5` kernels, three feature stages, pooling layers, and residual-style connections.

![Model 3 architecture](../assets/model3.jpg)

## Requirements

- Python `>= 3.12`
- [uv](https://docs.astral.sh/uv/)
- Jupyter Notebook or JupyterLab
- NVIDIA GPU and CUDA are optional; the code uses CUDA when available and falls back to CPU

The main dependencies declared in `pyproject.toml` are:

- PyTorch and torchvision
- NumPy and pandas
- Matplotlib and seaborn
- scikit-learn

## Installation

Move into the project directory:

```bash
cd cifar10-cnn
```

Create the environment and install dependencies with uv:

```bash
uv sync
```

Optionally install the Jupyter kernel:

```bash
uv run python -m ipykernel install --user --name cifar10-cnn
```

## Running the notebooks

Start Jupyter:

```bash
uv run --with jupyter jupyter notebook
```

Open the notebooks in this order:

- `src/notebooks/01_dataset.ipynb`
- `src/cifar10_cnn/model_1.ipynb`
- `src/cifar10_cnn/model_2.ipynb`
- `src/cifar10_cnn/model_3.ipynb`

The model notebooks convert CIFAR-10 images into tensors and normalize them to the `[-1, 1]` range. The training data loader uses a batch size of `4` and shuffles the training set.

## Training

The notebooks currently use:

- `CrossEntropyLoss`
- SGD
- `torch.device("cuda:0" if available, otherwise "cpu")`
- `2 epochs`

To train for longer, change the epoch loop:

```python
for epoch in range(2):
```

For example, to train for 50 epochs:

```python
for epoch in range(50):
```

## Project structure

```text
cifar10-cnn/
├── pyproject.toml
├── uv.lock
├── README.md
└── src/
    ├── cifar10_cnn/
    │   ├── __init__.py
    │   ├── model_1.ipynb
    │   ├── model_2.ipynb
    │   └── model_3.ipynb
    └── notebooks/
        └── 01_dataset.ipynb
```

## Notes

- The datasets and models are intended for educational use; results depend on hardware, the number of epochs, and random seed.
- Run at least 10 epochs for a meaningful evaluation, as required by the exercise.
- The notebooks may download the dataset from the internet on the first run.
