import numpy as np
from src.conformal_utils import weighted_quantile, calculate_coverage, calculate_precision, calculate_set_size

def run_crc_experiment(phat, labels, calib_indices, test_indices, alpha, use_stratification=False, n_groups=5):
    """
    Runs a Conformal Risk Control (CRC) experiment.
    This function implements both standard CRC and a stratified version of CRC.

    Args:
        phat (np.ndarray): Predicted probabilities for each pixel, typically (N_samples, N_pixels).
                           Assumes pixels are already sorted in descending order of probability for each image.
        labels (np.ndarray): Ground truth masks (N_samples, N_pixels).
        calib_indices (np.ndarray): Indices of samples for the calibration set.
        test_indices (np.ndarray): Indices of samples for the test set.
        alpha (float): Desired risk level (e.g., 0.1 for 90% coverage).
        use_stratification (bool): If True, applies stratification during calibration.
        n_groups (int): Number of strata if `use_stratification` is True.

    Returns:
        dict: A dictionary containing lists of 'coverage', 'gap', 'precision', and 'size' for the test set.
              Returns None if an error occurs or no valid samples are found.
    """
    try:
        # Get calibration set data
        calib_labels = labels[calib_indices]
        calib_phat = phat[calib_indices] # CRC uses raw phat as scores

        if use_stratification:
            # --- Stratified CRC ---
            # Compute phat sum for each calibration sample (used for stratification)
            calib_phat_sums = calib_phat.sum(axis=1)

            # Determine group boundaries based on percentiles of phat sums
            group_boundaries = [np.percentile(calib_phat_sums, 100 * i / n_groups) for i in range(n_groups + 1)]

            # Initialize thresholds for each group
            group_thresholds = []

            # Compute threshold for each group
            for group_id in range(n_groups):
                # Select samples for this group based on phat sums
                if group_id < n_groups - 1:
                    group_mask = (calib_phat_sums >= group_boundaries[group_id]) & \
                                 (calib_phat_sums < group_boundaries[group_id + 1])
                else:
                    # Last group includes the upper boundary
                    group_mask = (calib_phat_sums >= group_boundaries[group_id])

                group_calib_indices = np.where(group_mask)[0]

                # Skip if no samples in this group
                if len(group_calib_indices) == 0:
                    group_thresholds.append(np.nan)
                    continue

                # Get group data
                group_labels = calib_labels[group_calib_indices]
                group_scores = calib_phat[group_calib_indices] # Scores are raw phat for CRC

                # Compute weights based on positive label counts for this group
                row_pos_counts = np.sum(group_labels, axis=1)
                valid_rows = row_pos_counts > 0

                if np.sum(valid_rows) == 0:
                    group_thresholds.append(np.nan)
                    continue

                row_weights = np.zeros_like(row_pos_counts, dtype=np.float32)
                row_weights[valid_rows] = 1.0 / row_pos_counts[valid_rows]

                # Create weight matrix and flatten relevant data
                weights_matrix = np.repeat(row_weights[:, np.newaxis], group_labels.shape[1], axis=1)
                pos_mask = group_labels.ravel()

                if np.sum(pos_mask) == 0:
                    group_thresholds.append(np.nan)
                    continue

                flat_scores = group_scores.ravel()[pos_mask]
                flat_weights = weights_matrix.ravel()[pos_mask]

                # Compute weighted quantile for this group
                threshold = weighted_quantile(
                    flat_scores,
                    flat_weights,
                    q=alpha,
                    n_samples=len(group_calib_indices), # N_samples for deflation is size of *this group*
                    use_deflation=True
                )
                group_thresholds.append(threshold)

            # Make prediction on test set using group-specific thresholds
            test_phat = phat[test_indices]
            test_labels = labels[test_indices]
            test_phat_sums = test_phat.sum(axis=1)

            pred_mask = np.zeros_like(test_phat, dtype=bool)

            for test_idx in range(len(test_indices)):
                test_sum = test_phat_sums[test_idx]

                # Find the group this test sample belongs to
                group_id = 0
                while group_id < n_groups - 1 and test_sum >= group_boundaries[group_id + 1]:
                    group_id += 1

                # Use the corresponding threshold
                current_threshold = group_thresholds[group_id]
                if not np.isnan(current_threshold):
                    pred_mask[test_idx] = test_phat[test_idx] >= current_threshold
                else:
                    # Fallback: if a group's threshold is NaN, try to find a valid one
                    # This is a simple fallback, more sophisticated strategies could be used
                    found_fallback = False
                    for alt_group_id in range(n_groups):
                        if not np.isnan(group_thresholds[alt_group_id]):
                            pred_mask[test_idx] = test_phat[test_idx] >= group_thresholds[alt_group_id]
                            found_fallback = True
                            break
                    if not found_fallback:
                        pred_mask[test_idx] = False # If all thresholds are NaN, predict nothing

        else:
            # --- Standard CRC (Global Threshold) ---
            # Compute weights based on positive label counts for the entire calibration set
            row_pos_counts = np.sum(calib_labels, axis=1)
            valid_rows = row_pos_counts > 0

            if np.sum(valid_rows) == 0:
                raise ValueError("No valid positive samples in calibration set for global CRC.")

            row_weights = np.zeros_like(row_pos_counts, dtype=np.float32)
            row_weights[valid_rows] = 1.0 / row_pos_counts[valid_rows]

            # Create weight matrix and flatten relevant data
            weights_matrix = np.repeat(row_weights[:, np.newaxis], calib_labels.shape[1], axis=1)
            pos_mask = calib_labels.ravel()

            if np.sum(pos_mask) == 0:
                raise ValueError("No positive samples in calibration set for global CRC.")

            flat_scores = calib_phat.ravel()[pos_mask]
            flat_weights = weights_matrix.ravel()[pos_mask]

            # Compute global weighted quantile
            global_threshold = weighted_quantile(
                flat_scores,
                flat_weights,
                q=alpha,
                n_samples=len(calib_indices), # N_samples for deflation is total calibration size
                use_deflation=True
            )

            if np.isnan(global_threshold):
                raise ValueError("Invalid global threshold calculation for CRC.")

            # Make prediction on test set using the global threshold
            test_phat = phat[test_indices]
            test_labels = labels[test_indices]
            pred_mask = (test_phat >= global_threshold)

        # Calculate metrics for the test set
        coverage = calculate_coverage(pred_mask, test_labels)
        gap = np.abs(coverage - (1 - alpha))
        precision = calculate_precision(pred_mask, test_labels)
        set_size = calculate_set_size(pred_mask)

        return {
            'coverage': coverage.tolist(),
            'gap': gap.tolist(),
            'precision': precision.tolist(),
            'size': set_size.tolist()
        }

    except Exception as e:
        print(f"[CRC Experiment] Skipped due to error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None