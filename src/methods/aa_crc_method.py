import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from datetime import datetime
import os
import traceback
from scipy.optimize import minimize

from src.models import DifficultyPredictor
from src.conformal_utils import compute_tau_per_image_crc, _compute_loss_part, _integrate_one_sample, \
    _I_vec_fast, J, J_prime, calculate_coverage, calculate_precision, calculate_set_size


def run_aa_crc_experiment(phat, labels, images, train_indices, calib_indices, test_indices, alpha, output_dir):
    """
    Runs the Automatically Adaptive Conformal Risk Control (AA-CRC) experiment.
    AA-CRC trains a neural network (DifficultyPredictor) to predict image-specific thresholds,
    and then calibrates these predictions using an optimization process.

    Args:
        phat (np.ndarray): Raw predicted probabilities for each pixel (N_samples, N_pixels).
                           Assumes pixels are already sorted in descending order of probability.
        labels (np.ndarray): Ground truth masks (N_samples, N_pixels).
        images (np.ndarray): Original image data (N_samples, C, H, W).
        train_indices (np.ndarray): Indices for training the DifficultyPredictor.
        calib_indices (np.ndarray): Indices for calibrating the NN's threshold predictions.
        test_indices (np.ndarray): Indices for the final evaluation.
        alpha (float): Desired risk level.
        output_dir (str): Directory to save plots and intermediate results.

    Returns:
        dict: A dictionary containing lists of 'coverage', 'gap', 'precision', and 'size' for the test set.
              Returns None if an error occurs.
    """
    try:
        print(f"Running AA-CRC with alpha={alpha}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Convert numpy arrays to torch tensors and move to device
        # Reshape phat and labels if they are flattened
        phat_tensor = torch.tensor(phat).to(device).float()
        labels_tensor = torch.tensor(labels).to(device).bool()
        images_tensor = torch.tensor(images).to(device).float()

        if phat_tensor.ndim == 2:
            D = phat_tensor.shape[1]
            size = int(np.sqrt(D))
            if size * size == D:
                phat_tensor_reshaped = phat_tensor.reshape(-1, size, size)
                labels_tensor_reshaped = labels_tensor.reshape(-1, size, size)
            else:
                # If cannot reshape to square, assume it's already in the correct image-like format
                # or handle as flattened (which might not be suitable for CNN input if not square)
                print(f"Warning: phat/labels cannot be reshaped to square ({D} pixels). Keeping flattened for now.")
                phat_tensor_reshaped = phat_tensor # Will need to be handled carefully for CNN input
                labels_tensor_reshaped = labels_tensor
        else: # Already in image format (N, H, W) or (N, 1, H, W)
            phat_tensor_reshaped = phat_tensor
            labels_tensor_reshaped = labels_tensor

        # Prepare data splits
        train_phat = phat_tensor_reshaped[train_indices]
        train_labels = labels_tensor_reshaped[train_indices]
        train_images = images_tensor[train_indices]

        calib_phat = phat_tensor_reshaped[calib_indices]
        calib_labels = labels_tensor_reshaped[calib_indices]
        calib_images = images_tensor[calib_indices]

        test_phat = phat_tensor_reshaped[test_indices]
        test_labels = labels_tensor_reshaped[test_indices]
        test_images = images_tensor[test_indices]

        # --- Step 1: Train DifficultyPredictor ---
        print("Computing training image thresholds (CRC naive) for NN training...")
        # `compute_tau_per_image_crc` expects (N, H, W) or (N, N_pixels)
        # If train_phat is (N, H, W), it will be flattened internally.
        tau_train, _ = compute_tau_per_image_crc(train_phat, train_labels, alpha)

        print("Training ResNet-based DifficultyPredictor to predict thresholds...")
        difficulty_predictor = DifficultyPredictor().to(device)
        
        # Prepare combined inputs (image + prediction map) for the NN
        combined_train_inputs = []
        for i in range(len(train_indices)):
            # Ensure prediction map has the same spatial dimensions as the image
            pred_map = train_phat[i] if train_phat[i].ndim == 2 else train_phat[i].squeeze(0) # Handle (H,W) or (1,H,W)
            if pred_map.shape != train_images[i][0].shape: # Compare (H,W)
                pred_resized = F.interpolate(
                    pred_map.unsqueeze(0).unsqueeze(0), # (1,1,H,W)
                    size=train_images[i][0].shape, # target (H,W)
                    mode='bilinear',
                    align_corners=False # Important for reproducibility
                ).squeeze(0) # (1,H,W)
            else:
                pred_resized = pred_map.unsqueeze(0) # (1,H,W)
            
            # Concatenate image channels and prediction map channel
            combined_input = torch.cat([train_images[i], pred_resized], dim=0) # (C+1, H, W)
            combined_train_inputs.append(combined_input)
        
        combined_train_inputs = torch.stack(combined_train_inputs)
        train_dataset = TensorDataset(combined_train_inputs, tau_train.unsqueeze(1))
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=True)

        optimizer = optim.Adam(difficulty_predictor.parameters(), lr=0.0005)
        criterion = nn.MSELoss()
        epochs = 79 # As per original code
        for epoch in range(epochs):
            difficulty_predictor.train()
            epoch_loss = 0.0
            for img_batch, tau_batch in train_loader:
                img_batch, tau_batch = img_batch.to(device), tau_batch.to(device)
                optimizer.zero_grad()
                pred_tau = difficulty_predictor(img_batch)
                loss = criterion(pred_tau, tau_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if epoch < 10 or (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / len(train_loader):.6f}")

        # Get true and predicted tau values for training set for plotting
        true_tau_train = []
        pred_tau_train = []
        difficulty_predictor.eval()
        with torch.no_grad():
            for img_batch, tau_batch in train_loader:
                img_batch = img_batch.to(device)
                pred_tau = difficulty_predictor(img_batch).squeeze(1)
                pred_tau_train.append(pred_tau.cpu())
                true_tau_train.append(tau_batch.squeeze(1).cpu())
        pred_tau_train = torch.cat(pred_tau_train)
        true_tau_train = torch.cat(true_tau_train)

        # Plotting the NN's threshold prediction performance
        plt.figure(figsize=(4, 4))
        train_mse = torch.mean((true_tau_train - pred_tau_train) ** 2).item()
        plt.scatter(
            true_tau_train.numpy(),
            pred_tau_train.numpy(),
            alpha=0.3, label=f'Train MSE: {train_mse:.4f}', s=12
        )
        min_val = min(true_tau_train.min().item(), pred_tau_train.min().item())
        max_val = max(true_tau_train.max().item(), pred_tau_train.max().item())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal')
        plt.xlabel('True Threshold')
        plt.ylabel('Predicted Threshold')
        plt.title('AA-CRC Threshold Prediction')
        plt.legend()
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(os.path.join(output_dir, f'aa_crc_threshold_prediction_alpha_{alpha}_{timestamp}.png'))
        plt.close()

        # --- Step 2: Extract Embeddings and Optimize Theta ---
        print("Extracting feature embeddings for calibration and test sets...")
        difficulty_predictor.set_return_embedding(True)
        difficulty_predictor.eval()

        # Calibration set embeddings
        calib_combined_inputs = []
        for i in range(len(calib_indices)):
            pred_map = calib_phat[i] if calib_phat[i].ndim == 2 else calib_phat[i].squeeze(0)
            if pred_map.shape != calib_images[i][0].shape:
                pred_resized = F.interpolate(pred_map.unsqueeze(0).unsqueeze(0), size=calib_images[i][0].shape, mode='bilinear', align_corners=False).squeeze(0)
            else:
                pred_resized = pred_map.unsqueeze(0)
            combined_input = torch.cat([calib_images[i], pred_resized], dim=0)
            calib_combined_inputs.append(combined_input)
        calib_combined_inputs = torch.stack(calib_combined_inputs)
        calib_loader = DataLoader(TensorDataset(calib_combined_inputs), batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
        
        calib_embeddings = []
        with torch.no_grad():
            for img_batch in calib_loader:
                img_batch = img_batch[0].to(device) # DataLoader returns a tuple even for single tensor
                _, embedding = difficulty_predictor(img_batch)
                calib_embeddings.append(embedding.cpu().numpy())
        calib_embeddings = np.vstack(calib_embeddings)

        # Test set embeddings
        test_combined_inputs = []
        for i in range(len(test_indices)):
            pred_map = test_phat[i] if test_phat[i].ndim == 2 else test_phat[i].squeeze(0)
            if pred_map.shape != test_images[i][0].shape:
                pred_resized = F.interpolate(pred_map.unsqueeze(0).unsqueeze(0), size=test_images[i][0].shape, mode='bilinear', align_corners=False).squeeze(0)
            else:
                pred_resized = pred_map.unsqueeze(0)
            combined_input = torch.cat([test_images[i], pred_resized], dim=0)
            test_combined_inputs.append(combined_input)
        test_combined_inputs = torch.stack(test_combined_inputs)
        test_loader = DataLoader(TensorDataset(test_combined_inputs), batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
        
        test_embeddings = []
        with torch.no_grad():
            for img_batch in test_loader:
                img_batch = img_batch[0].to(device)
                _, embedding = difficulty_predictor(img_batch)
                test_embeddings.append(embedding.cpu().numpy())
        test_embeddings = np.vstack(test_embeddings)

        # Add bias term (column of ones) to embeddings
        calib_embeddings_with_bias = np.concatenate([np.ones((calib_embeddings.shape[0], 1)), calib_embeddings], axis=1)
        test_embeddings_with_bias = np.concatenate([np.ones((test_embeddings.shape[0], 1)), test_embeddings], axis=1)

        # Prepare calibration labels and phat for the optimization function J
        calib_labels_np = calib_labels.cpu().numpy()
        calib_phat_np = calib_phat.cpu().numpy()

        # Reshape calib_labels_np and calib_phat_np to (N, H, W) if they are flattened (N, N_pixels)
        if calib_labels_np.ndim == 2 and calib_labels_np.shape[1] == phat_tensor_reshaped.shape[-1] * phat_tensor_reshaped.shape[-2]:
            calib_labels_np = calib_labels_np.reshape(-1, phat_tensor_reshaped.shape[-2], phat_tensor_reshaped.shape[-1])
            calib_phat_np = calib_phat_np.reshape(-1, phat_tensor_reshaped.shape[-2], phat_tensor_reshaped.shape[-1])

        n_calib_samples = len(calib_indices)
        regularization = "ridge"
        lambda_reg = 0.01 # Default from original code

        print("Optimizing J(theta) using scipy.optimize.minimize...")
        initial_theta = np.random.uniform(0, 1, calib_embeddings_with_bias.shape[1])
        try:
            result = minimize(
                J, initial_theta,
                method="SLSQP", # Sequential Least SQuares Programming
                args=(calib_labels_np, calib_phat_np, calib_embeddings_with_bias,
                      alpha, n_calib_samples, regularization, lambda_reg),
                jac=J_prime, # Provide gradient for SLSQP
                options={"disp": True, "maxiter": 100},
                tol=1e-8
            )
            optimal_theta = result.x
            print(f"Optimization done. Final objective: {result.fun:.6f}")
        except Exception as e:
            print(f"Optimization failed: {e}. Using initial theta as fallback.")
            optimal_theta = initial_theta # Fallback if optimization fails

        # --- Step 3: Apply Adaptive Thresholds to Test Set ---
        print("Computing test adaptive thresholds...")
        # Thresholds are clamped to be non-negative, as they represent probabilities
        test_adaptive_thresholds = np.maximum(0, test_embeddings_with_bias @ optimal_theta)

        print("Evaluating test performance...")
        test_labels_np = test_labels.cpu().numpy()
        test_phat_np = test_phat.cpu().numpy()

        # Reshape test_labels_np and test_phat_np if they are flattened
        if test_labels_np.ndim == 2 and test_labels_np.shape[1] == phat_tensor_reshaped.shape[-1] * phat_tensor_reshaped.shape[-2]:
            test_labels_np = test_labels_np.reshape(-1, phat_tensor_reshaped.shape[-2], phat_tensor_reshaped.shape[-1])
            test_phat_np = test_phat_np.reshape(-1, phat_tensor_reshaped.shape[-2], phat_tensor_reshaped.shape[-1])


        coverages = []
        gaps = []
        precisions = []
        set_sizes = []
        target_coverage = 1 - alpha

        for i in range(len(test_indices)):
            threshold = test_adaptive_thresholds[i]
            test_sample_phat = test_phat_np[i]
            true_pos_labels = test_labels_np[i]

            # Flatten if still 2D (H,W) to match expected input for calculate_coverage etc.
            if test_sample_phat.ndim > 1:
                test_sample_phat_flat = test_sample_phat.reshape(-1)
                true_pos_labels_flat = true_pos_labels.reshape(-1)
            else:
                test_sample_phat_flat = test_sample_phat
                true_pos_labels_flat = true_pos_labels
            
            # Create prediction mask
            pred_mask_flat = (test_sample_phat_flat >= threshold)

            # Calculate metrics for this single sample
            # Note: calculate_coverage, precision, set_size expect (N, N_pixels) arrays,
            # so we need to wrap single samples in an array.
            current_coverage = calculate_coverage(pred_mask_flat[np.newaxis, :], true_pos_labels_flat[np.newaxis, :])
            current_precision = calculate_precision(pred_mask_flat[np.newaxis, :], true_pos_labels_flat[np.newaxis, :])
            current_set_size = calculate_set_size(pred_mask_flat[np.newaxis, :])

            if len(current_coverage) > 0: # Only record if coverage was valid (i.e., had true positives)
                coverages.extend(current_coverage.tolist())
                gaps.extend(np.abs(current_coverage - target_coverage).tolist())
                precisions.extend(current_precision.tolist())
                set_sizes.extend(current_set_size.tolist())

        return {
            'coverage': coverages,
            'gap': gaps,
            'precision': precisions,
            'size': set_sizes
        }

    except Exception as e:
        print(f"[AA-CRC Experiment] Skipped due to error: {str(e)}")
        traceback.print_exc()
        return None