# %% [markdown]
# # MALLORN Astronomical Classification Challenge (Hybrid GNN)
#
# Pipeline:
# 1. Load and clean lightcurves
# 2. Optional visualization of lightcurves                                                                          
# 3. Build temporal graphs + visibility features
# 4. Train and evaluate a hybrid GAT + MLP model
# 5. Optional Bayesian hyperparameter tuning (Optuna)
# 6. Predict test set and write Kaggle submission
#
# Notes:
# - Submission format is aligned to Data/sample_submission.csv.
# - Keep this file in cell format (#%%) for IDE notebooks.

# %% [markdown]
# ## 1. Imports and setup

# %%
import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch_geometric.nn import GATConv, global_mean_pool

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, confusion_matrix

# %% [markdown]
# ## 2. Configuration

# %%
@dataclass
class Config:
    data_dir: str = "Data"
    num_splits: int = 20

    sn_threshold: float = 2.0

    num_bands: int = 6
    time_window: float = 5.0
    lookahead_k: int = 3

    hidden_dim: int = 64
    gat_heads: int = 4
    dropout: float = 0.3

    batch_size: int = 32
    epochs: int = 30
    hpo_epochs: int = 8
    learning_rate: float = 5e-3
    weight_decay: float = 5e-4
    val_split: float = 0.2
    random_state: int = 42

    target_names: Tuple[str, str] = ("Non-TDE", "TDE")

    def __post_init__(self) -> None:
        self.band_mapping: Dict[str, int] = {
            "u": 0, "g": 1, "r": 2, "i": 3, "z": 4, "y": 5
        }
        self.node_feature_dim: int = 1 + self.num_bands
        self.vis_feature_dim: int = 3


config = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Using device: {device}")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(config.random_state)

# %% [markdown]
# ## 3. Data loading

# %%
def load_lightcurve_splits(
    data_dir: str,
    dataset_type: str = "train",
    num_splits: int = 20,
) -> pd.DataFrame:
    data_path = Path(data_dir)
    all_lightcurves = []

    for i in range(1, num_splits + 1):
        split_dir = data_path / f"split_{i:02d}"
        file_path = split_dir / f"{dataset_type}_full_lightcurves.csv"

        if file_path.exists():
            df = pd.read_csv(file_path)
            all_lightcurves.append(df)
            print(f"Loaded split_{i:02d}: {len(df):,} rows")

    if not all_lightcurves:
        raise FileNotFoundError(f"No {dataset_type} files found in {data_dir}")

    combined_df = pd.concat(all_lightcurves, ignore_index=True)
    print(
        f"Total: {len(combined_df):,} rows | {combined_df['object_id'].nunique():,} objects"
    )
    return combined_df


def load_target_labels(data_dir: str, label_file: str = "train_log.csv") -> pd.DataFrame:
    label_path = Path(data_dir) / label_file
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    labels_df = pd.read_csv(label_path)
    print(f"Loaded {len(labels_df):,} labels")
    print(labels_df["target"].value_counts())
    return labels_df


def load_sample_submission(
    data_dir: str,
    filename: str = "sample_submission.csv",
) -> pd.DataFrame:
    sample_path = Path(data_dir) / filename
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample submission not found: {sample_path}")
    return pd.read_csv(sample_path)


# %% [markdown]
# ## 4. Lightcurve visualization

# %%
def plot_lightcurves(
    df: pd.DataFrame,
    object_ids: Optional[List[str]] = None,
    max_objects: int = 6,
    time_col: str = "Time (MJD)",
    flux_col: str = "Flux",
    err_col: str = "Flux_err",
    band_col: str = "Filter",
    random_state: int = 42,
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    if "object_id" not in df.columns:
        raise ValueError("Expected column: object_id")

    unique_ids = df["object_id"].unique()
    if len(unique_ids) == 0:
        raise ValueError("No objects found in dataframe")

    if object_ids is None:
        rng = np.random.default_rng(random_state)
        size = min(max_objects, len(unique_ids))
        object_ids = list(rng.choice(unique_ids, size=size, replace=False))
    elif isinstance(object_ids, (str, int)):
        object_ids = [object_ids]

    bands = sorted(df[band_col].dropna().unique().tolist())
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(bands), 1)))
    band_to_color = {b: colors[i % len(colors)] for i, b in enumerate(bands)}

    fig, ax = plt.subplots(figsize=figsize)
    seen_bands = set()

    for obj_id in object_ids:
        obj_df = df[df["object_id"] == obj_id]
        if obj_df.empty:
            continue

        for band, band_df in obj_df.groupby(band_col):
            band_df = band_df.sort_values(time_col)
            color = band_to_color.get(band, "black")
            label = band if band not in seen_bands else None
            seen_bands.add(band)

            yerr = band_df[err_col] if err_col in band_df.columns else None
            ax.errorbar(
                band_df[time_col],
                band_df[flux_col],
                yerr=yerr,
                fmt="o-",
                markersize=3,
                linewidth=1,
                capsize=2,
                alpha=0.8,
                color=color,
                label=label,
            )

    ax.set_title("Lightcurves (sample)")
    ax.set_xlabel("Time (MJD)")
    ax.set_ylabel("Flux")
    ax.grid(True, alpha=0.3)
    if seen_bands:
        ax.legend(title="Band", ncols=min(3, len(seen_bands)))
    plt.tight_layout()
    plt.show()


# %% [markdown]
# ## 5. Cleaning and preprocessing

# %%
def clean_lightcurve_data(
    df: pd.DataFrame,
    flux_col: str = "Flux",
    flux_err_col: str = "Flux_err",
    sn_threshold: float = 2.0,
) -> pd.DataFrame:
    initial_count = len(df)
    df_clean = df.copy()

    valid_mask = (
        np.isfinite(df_clean[flux_col])
        & np.isfinite(df_clean[flux_err_col])
        & (df_clean[flux_err_col] > 0)
    )
    df_clean = df_clean[valid_mask]

    sn_ratio = np.abs(df_clean[flux_col]) / (df_clean[flux_err_col] + 1e-6)
    df_clean = df_clean[sn_ratio > sn_threshold]

    removed = initial_count - len(df_clean)
    print(
        f"Cleaning: {initial_count:,} -> {len(df_clean):,} (removed {removed:,})"
    )
    return df_clean


def encode_filter_bands(
    df: pd.DataFrame,
    band_col: str = "Filter",
    band_mapping: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    if band_mapping is None:
        band_mapping = config.band_mapping

    df = df.copy()
    df["band_encoded"] = df[band_col].map(band_mapping)
    unmapped = df["band_encoded"].isna().sum()
    if unmapped > 0:
        print(f"Warning: {unmapped} observations with unmapped bands")
        df = df.dropna(subset=["band_encoded"]).copy()
    df["band_encoded"] = df["band_encoded"].astype(int)
    return df


def merge_labels_with_lightcurves(
    lightcurves_df: pd.DataFrame, labels_df: pd.DataFrame
) -> pd.DataFrame:
    target_map = labels_df.set_index("object_id")["target"].to_dict()

    df_merged = lightcurves_df.copy()
    df_merged["target"] = df_merged["object_id"].map(target_map)

    before = df_merged["object_id"].nunique()
    df_merged = df_merged.dropna(subset=["target"])
    after = df_merged["object_id"].nunique()

    print(f"Objects with labels: {after:,}/{before:,}")
    return df_merged


# %% [markdown]
# ## 6. Visibility graph features

# %%
def compute_visibility_graph_features(time: np.ndarray, flux: np.ndarray) -> List[float]:
    sorted_idx = np.argsort(time)
    t = np.array(time)[sorted_idx]
    y = np.array(flux)[sorted_idx]
    n = len(t)

    if n < 2:
        return [0.0, 0.0, 0.0]

    G = nx.Graph()
    G.add_nodes_from(range(n))

    for i in range(n):
        max_height = -np.inf
        for j in range(i + 1, min(i + 20, n)):
            if y[j] > max_height:
                G.add_edge(i, j)
                max_height = y[j]
            if y[j] >= y[i]:
                break

    degrees = [deg for _, deg in G.degree()]
    avg_degree = np.mean(degrees) if degrees else 0.0

    try:
        clustering = nx.average_clustering(G)
    except Exception:
        clustering = 0.0

    density = nx.density(G)
    return [avg_degree, clustering, density]


# %% [markdown]
# ## 7. Graph construction

# %%
def build_temporal_graph(
    object_df: pd.DataFrame,
    config: Config,
    label: Optional[int] = None,
    object_id: Optional[str] = None,
    time_col: str = "Time (MJD)",
    flux_col: str = "Flux",
    band_col: str = "band_encoded",
) -> Optional[Data]:
    obj_sorted = object_df.sort_values(time_col).reset_index(drop=True)

    time = obj_sorted[time_col].values
    flux = obj_sorted[flux_col].values
    band = obj_sorted[band_col].values.astype(int)

    num_nodes = len(time)
    if num_nodes < 2:
        return None

    flux_mean = np.mean(flux)
    flux_std = np.std(flux) + 1e-6
    flux_norm = (flux - flux_mean) / flux_std

    band_one_hot = np.zeros((num_nodes, config.num_bands))
    band_one_hot[np.arange(num_nodes), band] = 1

    node_features = np.column_stack((flux_norm, band_one_hot))
    x = torch.tensor(node_features, dtype=torch.float)

    source_nodes = []
    target_nodes = []

    for i in range(num_nodes - 1):
        source_nodes.extend([i, i + 1])
        target_nodes.extend([i + 1, i])

    for i in range(num_nodes):
        for j in range(i + 1, min(i + 1 + config.lookahead_k, num_nodes)):
            if abs(time[i] - time[j]) < config.time_window:
                source_nodes.extend([i, j])
                target_nodes.extend([j, i])

    if source_nodes:
        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    vis_features = compute_visibility_graph_features(time, flux)

    data = Data(
        x=x,
        edge_index=edge_index,
        vis_features=torch.tensor([vis_features], dtype=torch.float),
    )

    if label is not None:
        data.y = torch.tensor([label], dtype=torch.long)
    if object_id is not None:
        data.object_id = object_id

    return data


def build_graph_dataset(
    df: pd.DataFrame,
    config: Config,
    object_id_col: str = "object_id",
    label_col: Optional[str] = None,
) -> Tuple[List[Data], List[str]]:
    dataset: List[Data] = []
    kept_ids: List[str] = []
    object_ids = df[object_id_col].unique()

    print(f"Building graphs for {len(object_ids):,} objects...")

    for i, obj_id in enumerate(object_ids, 1):
        if i % 500 == 0:
            print(f"  Progress: {i:,}/{len(object_ids):,}")

        obj_df = df[df[object_id_col] == obj_id]
        label = int(obj_df[label_col].iloc[0]) if label_col else None
        graph_data = build_temporal_graph(
            obj_df,
            config,
            label=label,
            object_id=obj_id,
        )

        if graph_data is not None:
            dataset.append(graph_data)
            kept_ids.append(obj_id)

    print(f"Built {len(dataset):,} graphs")
    return dataset, kept_ids


# %% [markdown]
# ## 8. Model

# %%
class HybridAstronomicalGNN(nn.Module):
    def __init__(
        self,
        node_dim: int,
        vis_dim: int,
        hidden_dim: int,
        num_classes: int,
        gat_heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.gat1 = GATConv(node_dim, hidden_dim, heads=gat_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * gat_heads, hidden_dim, heads=1, dropout=dropout)

        self.vis_mlp = nn.Linear(vis_dim, 32)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        vis_feat = data.vis_features

        x = F.elu(self.gat1(x, edge_index))
        x = F.elu(self.gat2(x, edge_index))
        graph_emb = global_mean_pool(x, batch)

        vis_emb = F.relu(self.vis_mlp(vis_feat))

        combined = torch.cat([graph_emb, vis_emb], dim=1)
        output = self.classifier(combined)
        return output


def create_model(config: Config, device: torch.device, silent: bool = False) -> nn.Module:
    model = HybridAstronomicalGNN(
        node_dim=config.node_feature_dim,
        vis_dim=config.vis_feature_dim,
        hidden_dim=config.hidden_dim,
        num_classes=len(config.target_names),
        gat_heads=config.gat_heads,
        dropout=config.dropout,
    ).to(device)

    if not silent:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(model)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    return model


# %% [markdown]
# ## 9. Training and evaluation

# %%
def train_one_epoch(
    model: nn.Module,
    train_loader: GeoDataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, batch.y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == batch.y).sum().item()
        total += batch.y.size(0)

    avg_loss = total_loss / max(len(train_loader), 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def evaluate_model(
    model: nn.Module,
    data_loader: GeoDataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            output = model(batch)
            loss = criterion(output, batch.y)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)

            y_true.extend(batch.y.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())

    avg_loss = total_loss / max(len(data_loader), 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, y_true, y_pred


def train_model(
    model: nn.Module,
    train_loader: GeoDataLoader,
    val_loader: GeoDataLoader,
    config: Config,
    device: torch.device,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(config.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc, _, _ = evaluate_model(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
            print(
                f"Epoch {epoch + 1:3d}/{config.epochs} | "
                f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
                f"Val Loss {val_loss:.4f} Acc {val_acc:.4f}"
            )

    return history


def print_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    target_names: Tuple[str, str],
) -> float:
    print("Classification Report")
    print(classification_report(y_true, y_pred, target_names=target_names))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix")
    print(cm)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro F1: {macro_f1:.4f}")
    return macro_f1


def plot_training_history(history: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training and Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    plt.show()


# %% [markdown]
# ## 10. Prediction and submission helpers

# %%
def predict(
    model: nn.Module,
    data_loader: GeoDataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            output = model(batch)
            probs = F.softmax(output, dim=1)
            preds = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_probs)


def make_submission(
    object_ids: List[str],
    predictions: List[int],
    data_dir: str = "Data",
    sample_filename: str = "sample_submission.csv",
    output_path: str = "submission.csv",
) -> pd.DataFrame:
    sample = load_sample_submission(data_dir, sample_filename)
    pred_df = pd.DataFrame({"object_id": object_ids, "prediction": predictions})

    merged = sample[["object_id"]].merge(pred_df, on="object_id", how="left")
    if merged["prediction"].isna().any():
        missing = merged[merged["prediction"].isna()]["object_id"].head(10).tolist()
        raise ValueError(
            "Missing predictions for some object_ids, first 10: " + ", ".join(missing)
        )

    merged["prediction"] = merged["prediction"].astype(int)
    merged.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")
    return merged


# %% [markdown]
# ## 11. Bayesian hyperparameter tuning (Optuna)

# %%
def run_bayesian_hpo(
    train_dataset: List[Data],
    val_dataset: List[Data],
    base_config: Config,
    device: torch.device,
    n_trials: int = 20,
) -> "optuna.Study":
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Optuna is required for Bayesian optimization. Install with: pip install optuna"
        ) from exc

    def objective(trial: "optuna.Trial") -> float:
        cfg = copy.deepcopy(base_config)
        cfg.hidden_dim = trial.suggest_int("hidden_dim", 32, 128, step=32)
        cfg.gat_heads = trial.suggest_categorical("gat_heads", [2, 4, 6, 8])
        cfg.dropout = trial.suggest_float("dropout", 0.1, 0.6)
        cfg.learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        cfg.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        cfg.batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        cfg.epochs = base_config.hpo_epochs

        train_loader = GeoDataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
        val_loader = GeoDataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

        model = create_model(cfg, device, silent=True)
        train_model(model, train_loader, val_loader, cfg, device, verbose=False)

        criterion = nn.CrossEntropyLoss()
        _, _, y_true, y_pred = evaluate_model(model, val_loader, criterion, device)
        if len(y_true) == 0:
            return 0.0
        return f1_score(y_true, y_pred, average="macro")

    sampler = optuna.samplers.TPESampler(seed=base_config.random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    print("Best F1:", study.best_value)
    print("Best params:", study.best_params)
    return study


# %% [markdown]
# ## 12. End-to-end pipelines

# %%
def prepare_training_data(config: Config) -> pd.DataFrame:
    print("Preparing training data")
    train_lc = load_lightcurve_splits(
        config.data_dir, dataset_type="train", num_splits=config.num_splits
    )
    labels = load_target_labels(config.data_dir)

    train_lc = clean_lightcurve_data(train_lc, sn_threshold=config.sn_threshold)
    train_lc = encode_filter_bands(train_lc, band_mapping=config.band_mapping)
    train_lc = merge_labels_with_lightcurves(train_lc, labels)

    print(
        f"Final training set: {len(train_lc):,} rows, "
        f"{train_lc['object_id'].nunique():,} objects"
    )
    return train_lc


def prepare_test_data(config: Config) -> pd.DataFrame:
    print("Preparing test data")
    test_lc = load_lightcurve_splits(
        config.data_dir, dataset_type="test", num_splits=config.num_splits
    )
    test_lc = clean_lightcurve_data(test_lc, sn_threshold=config.sn_threshold)
    test_lc = encode_filter_bands(test_lc, band_mapping=config.band_mapping)
    print(
        f"Final test set: {len(test_lc):,} rows, "
        f"{test_lc['object_id'].nunique():,} objects"
    )
    return test_lc


# %% [markdown]
# ## 13. Example usage (run cells in order)

# %%
# Step 1: Load and prepare training data
train_df = prepare_training_data(config)

# %%
# Step 2: Optional visualization (sample lightcurves)
plot_lightcurves(train_df, max_objects=6)

# %%
# Step 3: Build graph dataset
graph_dataset, graph_object_ids = build_graph_dataset(
     train_df, config, object_id_col="object_id", label_col="target"
 )

# %%
# Step 4: Train/validation split
labels = [data.y.item() for data in graph_dataset]
train_dataset, val_dataset = train_test_split(
     graph_dataset,
     test_size=config.val_split,
     stratify=labels,
     random_state=config.random_state,
 )

# %%
# Step 5: Data loaders
train_loader = GeoDataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
val_loader = GeoDataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

# %%
# Step 6: Train model
model = create_model(config, device)
history = train_model(model, train_loader, val_loader, config, device)

# %%
# Step 7: Evaluate
criterion = nn.CrossEntropyLoss()
_, _, y_true, y_pred = evaluate_model(model, val_loader, criterion, device)
macro_f1 = print_classification_metrics(y_true, y_pred, config.target_names)

# %%
# Step 8: Plot training history
plot_training_history(history, save_path="training_history.png")

# %%
# Step 9: Optional Bayesian hyperparameter search (Optuna)
study = run_bayesian_hpo(train_dataset, val_dataset, config, device, n_trials=20)
print(study.best_params)

# %%
# Step 10: Train final model and save

model = create_model(config, device)

history = train_model(model, train_loader, val_loader, config, device)

torch.save(

    {

        "model_state_dict": model.state_dict(),

        "config": config,

        "history": history,

    },

    "mallorn_gnn_model.pt",

)

# %%
# Step 11: Prepare test data and make predictions
test_df = prepare_test_data(config)
test_graphs, test_object_ids = build_graph_dataset(
    test_df, config, object_id_col="object_id", label_col=None
)
test_loader = GeoDataLoader(test_graphs, batch_size=config.batch_size, shuffle=False)
preds, probs = predict(model, test_loader, device)

# %%
# Step 12: Write Kaggle submission (aligned with sample_submission.csv)
submission_df = make_submission(
    test_object_ids,
    preds.tolist(),
    data_dir=config.data_dir,
    sample_filename="sample_submission.csv",
    output_path="submission.csv",
)
print(submission_df.head())


# %%
