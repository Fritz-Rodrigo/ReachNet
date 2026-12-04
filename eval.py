import torch
import os, json, csv
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Subset, DataLoader
from models.ReachNet import ReachNet
from data.data_prep import data_prep

# ----- Config -----
#MODEL_PATH = "trained_ReachNet1.pth"
MODEL_PATH = "ReachNet_100epochs.pth"
SPLIT_FILE = "split_indices.json"
#DATA_DIR = "../g7_v100"
DATA_DIR = "../235"
SAVE_TXT_DIR = "Predictions"
SAVE_METRICS = os.path.join(SAVE_TXT_DIR, "evaluation_metrics.csv")
BATCH_SIZE = 1
NUM_EXAMPLES = 2

os.makedirs(SAVE_TXT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Load data -----
print("📂 Loading dataset...")
dataset = data_prep(
    sf_dir=os.path.join(DATA_DIR, "sf"),
    bup_dir=os.path.join(DATA_DIR, "bup"),
    stl_dir=os.path.join(DATA_DIR, "ns")
)

with open(SPLIT_FILE, "r") as f:
    val_indices = json.load(f)["val"]

val_ds = Subset(dataset, val_indices)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ----- Load model -----
print(f"📥 Loading model from {MODEL_PATH}")
output_size = len(np.loadtxt(os.path.join(DATA_DIR, "bup", os.listdir(os.path.join(DATA_DIR, "bup"))[0])))
model = ReachNet(output_size)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()

# ----- Evaluate -----
print("Running inference on validation set...")

results = []
all_squared_errors = []
all_absolute_errors = []
all_gt = []
all_pred = []

with torch.no_grad():

    for i, (sf, bup, mesh, filenames, metadata) in enumerate(val_loader):

        sf = sf.to(device).float()
        bup = bup.to(device).float()

        pred = model(sf)

        pred = pred.cpu().numpy().reshape(-1)
        gt = bup.cpu().numpy().reshape(-1)

        # ---- Metrics ----
        errors = pred - gt

        mse = np.mean(errors ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(errors))
        max_error = np.max(np.abs(errors))
        relative_mae = mae / np.mean(np.abs(gt)) * 100

        ss_res = np.sum(errors ** 2)
        ss_tot = np.sum((gt - np.mean(gt)) ** 2)

        # ---- Example identifier ----
        example_id = os.path.splitext(
            os.path.basename(filenames[0])
        )[0].replace("_sf", "")

        results.append({
            "example": example_id,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "Max Error": max_error,
            "Relative MAE": relative_mae
        })

        all_squared_errors.extend(errors ** 2)
        all_absolute_errors.extend(np.abs(errors))
        all_gt.extend(gt)
        all_pred.extend(pred)

        # ---- Save prediction ----
        pred_path = os.path.join(SAVE_TXT_DIR, f"{example_id}_pred_bup.txt")
        np.savetxt(
            pred_path,
            pred
        )
        print(f"\nPrediction saved to {pred_path}")

        # ---- Plot selected examples ----
        if i < NUM_EXAMPLES:

            plt.figure(figsize=(10, 4))
            plt.plot(gt, label="Ground Truth", linewidth=2)
            plt.plot(pred, '.', label="Prediction")

            plt.title(f"ReachNet Prediction (Example {i})")
            plt.xlabel("Curve Index")
            plt.ylabel("Radius")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    SAVE_TXT_DIR,
                    f"{example_id}_pred_vs_gt.png"
                )
            )
            plt.close()

        print(
            f"{example_id}: "
            f"RMSE={rmse:.6f}, "
            f"MAE={mae:.6f}, "
            f"Max Error={max_error:.6f}, "
            f"Relative MAE={relative_mae:.6f}"
        )

# ----- Aggregate metrics -----

all_squared_errors = np.array(all_squared_errors)
all_absolute_errors = np.array(all_absolute_errors)
all_gt = np.array(all_gt)
all_pred = np.array(all_pred)

global_rmse = np.sqrt(np.mean(all_squared_errors))
global_mae = np.mean(all_absolute_errors)

global_ss_res = np.sum((all_gt - all_pred) ** 2)
global_ss_tot = np.sum((all_gt - np.mean(all_gt)) ** 2)

global_r2 = (
    1 - global_ss_res / global_ss_tot
    if global_ss_tot > 0 else np.nan
)

print("\n===== VALIDATION RESULTS =====")
print(f"Examples: {len(results)}")
print(f"Global RMSE: {global_rmse:.6f}")
print(f"Global MAE:  {global_mae:.6f}")

# ----- Save metrics -----

with open(SAVE_METRICS, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["example", "MSE", "RMSE", "MAE", "Max Error", "Relative MAE"]
    )

    writer.writeheader()
    writer.writerows(results)

    writer.writerow({
        "example": "GLOBAL",
        "MSE": np.mean(all_squared_errors),
        "RMSE": global_rmse,
        "MAE": global_mae,
        "Max Error": max_error,
        "Relative MAE": relative_mae
    })

print(f"\nMetrics saved to {SAVE_METRICS}")
