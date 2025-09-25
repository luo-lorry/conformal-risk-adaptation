import numpy as np
import matplotlib.pyplot as plt
import os
import random
import torch
import torch.nn.functional as F
import argparse

# Import necessary functions from src
from src.conformal_utils import compute_nonconformity_crc, compute_nonconformity_cra, \
    weighted_quantile, calculate_coverage
from src.methods.crc_method import run_crc_experiment # Reusing for global CRC
from src.methods.cra_method import run_cra_experiment # Reusing for CRA

def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def visualize_prediction_comparison(input_folder, alpha=0.1, n_groups=5, seed=42):
    """
    Creates a visual comparison of CRC and CRA prediction sets for selected samples.
    This function loads data, runs CRC (standard) and CRA experiments, then
    generates a plot showing original images, and the prediction sets from both methods.

    Args:
        input_folder (str): Path to the folder containing data files.
        alpha (float): Desired risk level for conformal methods.
        n_groups (int): Number of stratification groups for CRA.
        seed (int): Random seed for reproducibility.
    """
    set_seed(seed)

    # Ensure input folder exists
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder '{input_folder}' does not exist")

    # Create a results subfolder if it doesn't exist
    results_folder = os.path.join(input_folder, 'results')
    os.makedirs(results_folder, exist_ok=True)

    # Load data
    print(f"Loading data from {input_folder} for visualization...")
    phat_sorted_path = os.path.join(input_folder, 'phat_sorted.npy')
    phat_calibrated_path = os.path.join(input_folder, 'phat_calibrated.npy')
    label_sorted_path = os.path.join(input_folder, 'label_sorted.npy')
    images_path = os.path.join(input_folder, 'test_images_tensor.npy')

    if not os.path.exists(phat_sorted_path): raise FileNotFoundError(f"File not found: {phat_sorted_path}")
    if not os.path.exists(label_sorted_path): raise FileNotFoundError(f"File not found: {label_sorted_path}")
    if not os.path.exists(images_path): raise FileNotFoundError(f"File not found: {images_path}. Images are required for visualization.")

    phat_raw = np.load(phat_sorted_path).astype(np.float32)
    phat_cal = np.load(phat_calibrated_path).astype(np.float32) if os.path.exists(phat_calibrated_path) else phat_raw
    labels = np.load(label_sorted_path).astype(bool)
    images_original = np.load(images_path).astype(np.float32)

    # Filter out samples with no positive labels in the ground truth
    # This is crucial for coverage calculation to avoid NaNs
    has_positive_labels = labels.sum(axis=1) > 0
    phat_raw = phat_raw[has_positive_labels]
    phat_cal = phat_cal[has_positive_labels]
    labels = labels[has_positive_labels]
    images_original = images_original[has_positive_labels]

    n_samples = phat_raw.shape[0]
    if n_samples == 0:
        print("No samples with positive labels found after filtering. Cannot perform visualization.")
        return

    # Assuming images_original are (N, C, H, W)
    img_height, img_width = images_original.shape[-2], images_original.shape[-1]

    # Split data into calibration and test sets (using a fixed ratio for visualization)
    test_ratio = 0.3
    perm = np.random.permutation(n_samples)
    
    n_calib = int(n_samples * (1 - test_ratio))
    calib_indices = perm[:n_calib]
    test_indices = perm[n_calib:]

    if len(test_indices) == 0:
        print("Not enough samples for the test set. Adjust test_ratio or input data.")
        return

    # Run experiments for CRC (standard) and CRA
    print("Running CRC (standard) experiment for visualization...")
    # For visualization, we need the prediction masks for each test sample
    # run_crc_experiment returns coverage, gap, precision, size. We need to modify it
    # or create a helper to return the actual pred_mask.
    # For simplicity here, we'll re-implement the prediction part.

    # --- CRC (Standard) Calibration ---
    calib_labels_crc = labels[calib_indices]
    calib_phat_crc = phat_raw[calib_indices]

    row_pos_counts_crc = np.sum(calib_labels_crc, axis=1)
    valid_rows_crc = row_pos_counts_crc > 0
    if np.sum(valid_rows_crc) == 0:
        print("No valid positive samples in CRC calibration set. Skipping CRC visualization.")
        crc_pred_masks = np.zeros_like(phat_raw[test_indices], dtype=bool) # Empty masks
        crc_coverages_all = np.array([0.0] * len(test_indices))
    else:
        row_weights_crc = np.zeros_like(row_pos_counts_crc, dtype=np.float32)
        row_weights_crc[valid_rows_crc] = 1.0 / row_pos_counts_crc[valid_rows_crc]
        weights_matrix_crc = np.repeat(row_weights_crc[:, np.newaxis], calib_labels_crc.shape[1], axis=1)
        pos_mask_flat_crc = calib_labels_crc.ravel()
        flat_scores_crc = calib_phat_crc.ravel()[pos_mask_flat_crc]
        flat_weights_crc = weights_matrix_crc.ravel()[pos_mask_flat_crc]

        global_threshold_crc = weighted_quantile(
            flat_scores_crc, flat_weights_crc, q=alpha, n_samples=len(calib_indices), use_deflation=True
        )
        if np.isnan(global_threshold_crc):
            print("CRC global threshold is NaN. Skipping CRC visualization.")
            crc_pred_masks = np.zeros_like(phat_raw[test_indices], dtype=bool) # Empty masks
            crc_coverages_all = np.array([0.0] * len(test_indices))
        else:
            crc_pred_masks = (phat_raw[test_indices] >= global_threshold_crc)
            crc_coverages_all = calculate_coverage(crc_pred_masks, labels[test_indices])


    print("Running CRA experiment for visualization...")
    # --- CRA Calibration ---
    calib_labels_cra = labels[calib_indices]
    calib_phat_cra = phat_cal[calib_indices]
    calib_scores_cra = compute_nonconformity_cra(calib_phat_cra)
    calib_phat_sums_cra = calib_phat_cra.sum(axis=1)

    group_boundaries_cra = [np.percentile(calib_phat_sums_cra, 100 * i / n_groups) for i in range(n_groups + 1)]
    group_thresholds_cra = []

    for group_id in range(n_groups):
        if group_id < n_groups - 1:
            group_mask_cra = (calib_phat_sums_cra >= group_boundaries_cra[group_id]) & \
                             (calib_phat_sums_cra < group_boundaries_cra[group_id + 1])
        else:
            group_mask_cra = (calib_phat_sums_cra >= group_boundaries_cra[group_id])

        group_calib_indices_cra = np.where(group_mask_cra)[0]
        if len(group_calib_indices_cra) == 0:
            group_thresholds_cra.append(np.nan)
            continue

        group_labels_cra = calib_labels_cra[group_calib_indices_cra]
        group_scores_cra = calib_scores_cra[group_calib_indices_cra]

        row_pos_counts_cra = np.sum(group_labels_cra, axis=1)
        valid_rows_cra = row_pos_counts_cra > 0
        if np.sum(valid_rows_cra) == 0:
            group_thresholds_cra.append(np.nan)
            continue

        row_weights_cra = np.zeros_like(row_pos_counts_cra, dtype=np.float32)
        row_weights_cra[valid_rows_cra] = 1.0 / row_pos_counts_cra[valid_rows_cra]
        weights_matrix_cra = np.repeat(row_weights_cra[:, np.newaxis], group_labels_cra.shape[1], axis=1)
        pos_mask_flat_cra = group_labels_cra.ravel()
        flat_scores_cra = group_scores_cra.ravel()[pos_mask_flat_cra]
        flat_weights_cra = weights_matrix_cra.ravel()[pos_mask_flat_cra]

        threshold_cra = weighted_quantile(
            flat_scores_cra, flat_weights_cra, q=alpha, n_samples=len(group_calib_indices_cra), use_deflation=True
        )
        group_thresholds_cra.append(threshold_cra)

    # --- CRA Test Set Prediction ---
    test_phat_cra = phat_cal[test_indices]
    test_labels_cra = labels[test_indices]
    test_scores_cra = compute_nonconformity_cra(test_phat_cra)
    test_phat_sums_cra = test_phat_cra.sum(axis=1)

    cra_pred_masks = np.zeros_like(test_phat_cra, dtype=bool)
    cra_coverages_all = np.zeros(len(test_indices))

    for test_idx_local in range(len(test_indices)):
        test_sum = test_phat_sums_cra[test_idx_local]
        group_id = 0
        while group_id < n_groups - 1 and test_sum >= group_boundaries_cra[group_id + 1]:
            group_id += 1

        current_threshold_cra = group_thresholds_cra[group_id]
        if not np.isnan(current_threshold_cra):
            cra_pred_masks[test_idx_local] = test_scores_cra[test_idx_local] >= current_threshold_cra
        else:
            found_fallback = False
            for alt_group_id in range(n_groups):
                if not np.isnan(group_thresholds_cra[alt_group_id]):
                    cra_pred_masks[test_idx_local] = test_scores_cra[test_idx_local] >= group_thresholds_cra[alt_group_id]
                    found_fallback = True
                    break
            if not found_fallback:
                cra_pred_masks[test_idx_local] = False

        current_coverage = calculate_coverage(cra_pred_masks[test_idx_local:test_idx_local+1], test_labels_cra[test_idx_local:test_idx_local+1])
        if len(current_coverage) > 0:
            cra_coverages_all[test_idx_local] = current_coverage[0]
        else:
            cra_coverages_all[test_idx_local] = 0.0 # No positive labels, so coverage is 0.0

    # Define colors for visualization
    HIT_COLOR = np.array([255, 255, 255])  # True positive (white)
    MISSED_COLOR = np.array([255, 69, 85])  # False negative (red)
    MISFIRE_COLOR = np.array([64, 181, 188])  # False positive (teal)

    # Target CRC coverage values for selecting samples
    target_coverages_for_selection = [0.85, 0.9, 0.95, 0.99, 0.995]
    selected_sample_indices = [] # Stores local test_indices for plotting

    # For each target coverage, find 2 samples closest to that value based on CRC coverage
    for target_cov_val in target_coverages_for_selection:
        if len(crc_coverages_all) == 0: # If CRC had no valid samples
            break
        distance_to_target = np.abs(crc_coverages_all - target_cov_val)
        closest_indices = np.argsort(distance_to_target)[:2].tolist()
        selected_sample_indices.extend(closest_indices)
    
    # Remove duplicates and sort
    selected_sample_indices = sorted(list(set(selected_sample_indices)))
    
    if not selected_sample_indices:
        print("No suitable samples found for visualization. Check data or alpha values.")
        return

    # Create visualization figure with 3 rows and N_selected_samples columns
    num_cols = len(selected_sample_indices)
    fig, axes = plt.subplots(3, num_cols, figsize=(2.5 * num_cols, 7)) # Adjusted figsize for better aspect ratio

    # Add column group labels at the top
    for i, target_cov_val in enumerate(target_coverages_for_selection):
        # Find the column index for the first sample selected for this target_cov_val
        # This is a bit tricky if selected_sample_indices is sparse.
        # A simpler approach is to just label each column with its sample's CRC coverage.
        pass # Will add FNR to each subplot title instead

    # For each selected sample, create visualizations
    for col_idx, local_test_idx in enumerate(selected_sample_indices):
        original_global_idx = test_indices[local_test_idx]

        # Get original image and mask
        mask_flat = labels[original_global_idx]
        img_original = images_original[original_global_idx] # Shape (C, H, W)

        # Reshape image for display (H, W, C) and normalize
        img_display = img_original.transpose(1, 2, 0)
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())

        # Get prediction masks for this sample
        crc_pred = crc_pred_masks[local_test_idx]
        cra_pred = cra_pred_masks[local_test_idx]

        # Reshape masks back to original image dimensions
        mask_reshaped = mask_flat.reshape(img_height, img_width)
        crc_pred_reshaped = crc_pred.reshape(img_height, img_width)
        cra_pred_reshaped = cra_pred.reshape(img_height, img_width)

        # Calculate FNR for display
        crc_coverage = crc_coverages_all[local_test_idx]
        cra_coverage = cra_coverages_all[local_test_idx]
        crc_fnr = 1 - crc_coverage
        cra_fnr = 1 - cra_coverage

        # Create visualization arrays
        crc_viz = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        cra_viz = np.zeros((img_height, img_width, 3), dtype=np.uint8)

        # CRC visualization
        tp_crc = np.logical_and(crc_pred_reshaped, mask_reshaped)  # True positives
        fn_crc = np.logical_and(np.logical_not(crc_pred_reshaped), mask_reshaped)  # False negatives
        fp_crc = np.logical_and(crc_pred_reshaped, np.logical_not(mask_reshaped))  # False positives

        crc_viz[tp_crc] = HIT_COLOR
        crc_viz[fn_crc] = MISSED_COLOR
        crc_viz[fp_crc] = MISFIRE_COLOR

        # CRA visualization
        tp_cra = np.logical_and(cra_pred_reshaped, mask_reshaped)  # True positives
        fn_cra = np.logical_and(np.logical_not(cra_pred_reshaped), mask_reshaped)  # False negatives
        fp_cra = np.logical_and(cra_pred_reshaped, np.logical_not(mask_reshaped))  # False positives

        cra_viz[tp_cra] = HIT_COLOR
        cra_viz[fn_cra] = MISSED_COLOR
        cra_viz[fp_cra] = MISFIRE_COLOR

        # Plot original image (top row)
        axes[0, col_idx].imshow(img_display)
        axes[0, col_idx].axis('off')
        if col_idx == 0: axes[0, col_idx].set_ylabel('Original Image', rotation=90, va='center', ha='right', fontsize=12)

        # Plot CRC result (middle row)
        axes[1, col_idx].imshow(crc_viz)
        axes[1, col_idx].set_title(f"FNR={crc_fnr:.3f}", fontsize=10)
        axes[1, col_idx].axis('off')
        if col_idx == 0: axes[1, col_idx].set_ylabel('CRC Prediction', rotation=90, va='center', ha='right', fontsize=12)

        # Plot CRA result (bottom row)
        axes[2, col_idx].imshow(cra_viz)
        axes[2, col_idx].set_title(f"FNR={cra_fnr:.3f}", fontsize=10)
        axes[2, col_idx].axis('off')
        if col_idx == 0: axes[2, col_idx].set_ylabel('CRA Prediction', rotation=90, va='center', ha='right', fontsize=12)

    plt.tight_layout(rect=[0.02, 0, 1, 0.98]) # Adjust rect to make space for y-labels and title
    
    # Save visualization to results folder
    output_path = os.path.join(results_folder, f"crc_vs_cra_comparison_alpha_{int(alpha * 100)}.png")
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"Visualization saved as {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate visual comparison of CRC vs CRA prediction sets.")
    parser.add_argument("--input_folder", type=str, default="./data/POLYPS",
                        help="Path to the folder containing data files (phat_sorted.npy, etc.).")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Alpha value for conformal methods.")
    parser.add_argument("--n_groups", type=int, default=5,
                        help="Number of stratification groups for CRA.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    args = parser.parse_args()

    visualize_prediction_comparison(args.input_folder, args.alpha, args.n_groups, args.seed)


if __name__ == "__main__":
    main()