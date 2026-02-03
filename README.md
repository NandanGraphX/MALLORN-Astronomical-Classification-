# MALLORN Astronomical Classification (Hybrid GNN)

This project builds a hybrid **Graph Attention Network (GAT) + MLP** to classify astronomical lightcurves (TDE vs Non-TDE). The pipeline cleans lightcurves, converts each object into a temporal graph, trains a GNN, and produces Kaggle-ready submissions.

## Repo layout
```
MALLORN Astronomical Classification Challenge/
  README.md
  requirements.txt
  .gitignore
  Data/
    README.md
  notebooks/
    mallorn_gnn.ipynb
  src/
    integrated_gnn_model.py
    gnn_model.py
    TDE GNN Prototype.py
  outputs/
    training_history.png
    submission.csv
    test_predictions.csv
    mallorn_gnn_model.pt
```

## Quickstart (local)
1) Create a virtual environment (optional) and install dependencies:
```
pip install -r requirements.txt
```

2) Run the notebook from the repo root:
```
jupyter notebook notebooks/mallorn_gnn.ipynb
```

**Note:** The code expects `config.data_dir = "Data"`. If you run the notebook from another working directory, update `data_dir` accordingly (e.g., `../Data`).

## Data
The dataset is not included in this repo. Put your downloaded CSVs into `Data/` following the expected structure documented in `Data/README.md`.

## Colab
Open the notebook on Colab and run:
```
!git clone https://github.com/<your-username>/<your-repo>.git
%cd <your-repo>
!pip install -r requirements.txt
```

**PyTorch Geometric note:** `torch-geometric` sometimes requires version-specific wheels. If you hit install issues, use the official install guide:
```
https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html
```

## Outputs
Training plots, predictions, and model checkpoints are saved to `outputs/` and are ignored by git by default.
