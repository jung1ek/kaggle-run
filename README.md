# kaggle-run

Run a local Python project on a Kaggle GPU from the terminal.

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/YOUR_USERNAME/kaggle-run.git
```

# kaggle-run

## Install Kaggle

```bash
pip install -U kaggle
```

## Authenticate

```bash
kaggle auth login
```

## Set your username

```bash
export KAGGLE_USERNAME="your_kaggle_username"
```

## Usage

Given a project:

```text
my-project/
├── train.py
├── model.py
├── dataset.py
└── requirements.txt
```

Run:

```bash
cd my-project

kaggle-run train.py
```

The project is packaged and uploaded to Kaggle.

The training script runs on a Kaggle GPU.

Outputs are downloaded to:

```text
kaggle-output/
```

## Passing arguments

```bash
kaggle-run train.py \
    --epochs 100 \
    --batch-size 32
```

## Select GPU

```bash
kaggle-run train.py \
    --gpu NvidiaTeslaT4
```

## Set timeout

### Default

```bash
kaggle-run train.py
```

### Two hours

```bash
kaggle-run train.py \
    --timeout 7200
```

### Six hours

```bash
kaggle-run train.py \
    --timeout 21600
```

## Disable output download

```bash
kaggle-run train.py \
    --no-download
```

## Requirements

If the project contains:

```text
requirements.txt
```

dependencies are installed automatically on Kaggle before the training script runs.

Avoid putting PyTorch/CUDA packages in `requirements.txt` unless you specifically need to replace Kaggle's installed versions.

## Architecture

```text
kaggle-run train.py
        │
        ▼
      cli.py
        │
        ▼
     runner.py
        │
   ┌────┼───────────┐
   ▼    ▼           ▼
project launcher   kaggle
  .py     .py        .py
   │      │           │
   └──────┼───────────┘
          ▼
       Kaggle GPU
          │
          ▼
      train.py
          │
          ▼
   kaggle-output/
```
```
runner.py runs locally and orchestrates.
launcher.py generates code that runs remotely.
kaggle.py communicates with the remote Kaggle service.
```