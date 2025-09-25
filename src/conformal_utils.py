import numpy as np
import math
import torch
import torch.nn.functional as F
from scipy.optimize import minimize # For AA-CRC J function

def compute_nonconformity_cra(phat):
    """
    CRA: Cumulative Ratio based Conformity score.
    Calculates a score for each pixel based on its rank within the image's predicted probabilities.
    This score represents the proportion of total probability mass accumulated up to that pixel.

    Args:
        phat (np.ndarray): Predicted probabilities for each pixel, typically (N_samples, N_pixels).
                           Assumes pixels are already sorted in descending order of probability for each image.

    Returns:
        np.ndarray: Non-conformity scores (N_samples, N_pixels).
    """
    # Sum of probabilities for each image (row)
    row_sums = phat.sum(axis=1, keepdims=True)
    # Cumulative sum from right to left (largest probabilities first)
    reverse_cumsum = np.cumsum(phat[:, ::-1], axis=1)[:, ::-1]
    # Normalize by total sum to get the proportion
    return reverse_cumsum / (row_sums + 1e-12) # Add small epsilon to prevent division by zero


def compute_nonconformity_crc(phat):
    """
    CRC: Direct phat non-conformity score.
    The non-conformity score is simply the predicted probability itself.

    Args:
        phat (np.ndarray): Predicted probabilities for each pixel, typically (N_samples, N_pixels).

    Returns:
        np.ndarray: Non-conformity scores (N_samples, N_pixels).
    """
    return phat


def weighted_quantile(values, weights, q, n_samples, use_deflation=True):
    """
    Compute weighted quantile for non-conformity scores with optional alpha deflation.
    This function finds the threshold tau such that a certain quantile of the weighted
    scores is met. The weights are typically inverse of the number of positive pixels
    in each image to account for varying image sizes.

    Args:
        values (np.ndarray): 1D array of non-conformity scores (e.g., from positive pixels).
        weights (np.ndarray): 1D array of corresponding weights for each score.
        q (float): The desired quantile level (e.g., alpha for false negative rate).
        n_samples (int): Number of calibration samples used to compute the scores.
        use_deflation (bool): Whether to apply the alpha deflation formula for finite-sample guarantees.

    Returns:
        float: The computed weighted quantile (threshold). Returns np.nan if total weight is too small.
    """
    # Apply alpha deflation formula if requested
    if use_deflation:
        # This formula is for controlling the (1-alpha) quantile of the *loss*
        # For non-conformity scores, it's typically for the alpha-th quantile.
        # The original paper's Eq 3 for tau involves (n+1)alpha - B / (n+1)
        # The code's `deflated_q = 1 - math.ceil((n_samples + 1) * (1 - q)) / n_samples`
        # seems to be for a different type of deflation, possibly for coverage.
        # Let's stick to the code's version for now, as it's what was provided.
        deflated_q = 1 - math.ceil((n_samples + 1) * (1 - q)) / n_samples
    else:
        deflated_q = q

    # Sort values and weights by values
    sorted_idx = np.argsort(values)
    sorted_values = values[sorted_idx]
    sorted_weights = weights[sorted_idx]

    # Compute cumulative weights
    cum_weights = np.cumsum(sorted_weights)
    total_weight = cum_weights[-1]

    if total_weight <= 1e-12: # Handle cases with no valid weights
        return np.nan

    # Find the target cumulative weight
    target = deflated_q * total_weight
    
    # Find the index where the cumulative weight first exceeds the target
    # `side='right'` means it returns the first index `i` such that `a[i] > v`.
    # If `target` is greater than all `cum_weights`, `index` will be `len(cum_weights)`.
    index = np.searchsorted(cum_weights, target, side='right')

    if index == 0:
        # If target is less than or equal to the first cumulative weight, return the smallest value
        return sorted_values[0]
    elif index >= len(sorted_values):
        # If target is greater than all cumulative weights, return the largest value
        return sorted_values[-1]
    else:
        # Return the value at the found index-1 (or index depending on exact quantile definition)
        # The original code uses `index - 1` for `side='right'`, which means it takes the value
        # *before* the cumulative weight exceeds the target.
        return sorted_values[index - 1]


def calculate_coverage(pred_mask, true_labels):
    """
    Calculate the average coverage for valid samples (ignoring samples with no positive labels).
    Coverage for an image is `TP / (TP + FN)` or `(pred_mask & true_labels).sum() / true_labels.sum()`.

    Args:
        pred_mask (np.ndarray): Boolean prediction mask (N_samples, N_pixels).
        true_labels (np.ndarray): Boolean ground truth labels (N_samples, N_pixels).

    Returns:
        np.ndarray: 1D array of coverage values for valid samples.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        # Calculate TP and total positives for each sample
        true_positives = np.sum(pred_mask & true_labels, axis=1)
        total_positives = np.sum(true_labels, axis=1)

        # Calculate coverage, handling division by zero for samples with no true positives
        coverage = np.where(total_positives > 0, true_positives / total_positives, np.nan)

    # Filter out NaN values (samples with no true positives)
    valid_coverage = coverage[~np.isnan(coverage)]

    return valid_coverage


def calculate_precision(pred_mask, true_labels):
    """
    Calculate precision (TP / (TP + FP)) for each sample.

    Args:
        pred_mask (np.ndarray): Boolean prediction mask (N_samples, N_pixels).
        true_labels (np.ndarray): Boolean ground truth labels (N_samples, N_pixels).

    Returns:
        np.ndarray: 1D array of precision values for valid samples.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        # Calculate TP and total predicted positives for each sample
        true_positives = np.sum(pred_mask & true_labels, axis=1)
        total_predicted_positives = np.sum(pred_mask, axis=1)

        # Calculate precision, handling division by zero for samples with no predicted positives
        precision = np.where(total_predicted_positives > 0, true_positives / total_predicted_positives, np.nan)

    # Filter out NaN values (samples with no predicted positives)
    valid_precision = precision[~np.isnan(precision)]

    return valid_precision


def calculate_set_size(pred_mask):
    """
    Calculate relative set size (number of pixels in prediction / total pixels).

    Args:
        pred_mask (np.ndarray): Boolean prediction mask (N_samples, N_pixels).

    Returns:
        np.ndarray: 1D array of normalized set sizes.
    """
    total_pixels = pred_mask.shape[1]
    set_sizes = np.sum(pred_mask, axis=1) / total_pixels
    return set_sizes


def compute_tau_per_image_crc(sigmoids, masks, alpha):
    """
    Computes a per-image threshold (tau) for CRC-like methods.
    For each image, it sorts the predicted probabilities of positive pixels
    and selects the (alpha * num_positives)-th value as the threshold.

    Args:
        sigmoids (torch.Tensor): Predicted probabilities for images (N, H, W or N, N_pixels).
        masks (torch.Tensor): Ground truth masks (N, H, W or N, N_pixels).
        alpha (float): Desired risk level.

    Returns:
        tuple: (tau_per_image, per_image_coverage)
            tau_per_image (torch.Tensor): 1D tensor of thresholds, one for each image.
            per_image_coverage (torch.Tensor): 1D tensor of coverage achieved with the computed tau.
    """
    # Ensure inputs are tensors and on the correct device
    if isinstance(sigmoids, np.ndarray):
        sigmoids = torch.from_numpy(sigmoids)
    if isinstance(masks, np.ndarray):
        masks = torch.from_numpy(masks)
    
    device = sigmoids.device if sigmoids.is_cuda else torch.device("cpu")
    sigmoids = sigmoids.to(device)
    masks = masks.to(device)

    # Flatten if not already flattened
    if sigmoids.ndim > 2:
        sigmoids = sigmoids.reshape(sigmoids.shape[0], -1)
        masks = masks.reshape(masks.shape[0], -1)

    N = sigmoids.shape[0]
    tau_per_image = torch.zeros(N, device=device)
    per_image_coverage = torch.zeros(N, device=device)

    for i in range(N):
        img_pred = sigmoids[i]
        img_mask = masks[i]
        positive_pixels = (img_mask > 0)
        num_positives = positive_pixels.sum().item()

        if num_positives > 0:
            # Extract probabilities for positive pixels
            positive_probs = img_pred[positive_pixels]
            # Sort them to find the alpha-th quantile
            sorted_probs, _ = torch.sort(positive_probs)
            
            # Determine the index for the threshold.
            # k is the index such that sorted_probs[k] is the (alpha * num_positives)-th smallest probability.
            # We want to control false negatives, so we want to include pixels with high probabilities.
            # The threshold tau_i should be chosen such that 1-alpha of positive pixels are covered.
            # This means alpha of positive pixels are *not* covered.
            # So, we take the alpha-th smallest probability among positive pixels.
            k_idx = min(int(alpha * num_positives), num_positives - 1)
            tau_i = sorted_probs[k_idx].item()

            # Construct prediction set and calculate coverage for this image
            pred_set = (img_pred >= tau_i).float()
            true_positives = (pred_set * img_mask).sum().item()
            per_image_coverage[i] = true_positives / num_positives
        else:
            # If no positive pixels, set a default tau and full coverage
            tau_i = 0.5 # Arbitrary, as it won't affect coverage calculation for this image
            per_image_coverage[i] = 1.0
        
        tau_per_image[i] = tau_i
    
    return tau_per_image, per_image_coverage


def find_t_binary(pred_taus, phats, labels, alpha, search_range=(-0.5, 0.5), tol=1e-4):
    """
    Performs a binary search to find an additive constant 't' that, when applied
    to predicted taus, achieves the target marginal coverage (1-alpha) on the
    calibration set. Used in ThreshReg and SplineReg methods.

    Args:
        pred_taus (torch.Tensor): Predicted thresholds for each calibration sample (N_calib).
        phats (torch.Tensor): Predicted probabilities for calibration samples (N_calib, N_pixels).
        labels (torch.Tensor): Ground truth labels for calibration samples (N_calib, N_pixels).
        alpha (float): Desired risk level.
        search_range (tuple): (min_t, max_t) for the binary search.
        tol (float): Tolerance for the binary search.

    Returns:
        float: The calibrated additive constant 't'.
    """
    low, high = search_range
    target_coverage = 1 - alpha

    while high - low > tol:
        mid = (low + high) / 2
        adj_taus = torch.clamp(pred_taus + mid, 0.0, 1.0) # Apply 't' and clamp

        coverages = []
        for i in range(len(phats)):
            tau_i = adj_taus[i].item()
            # Flatten phats and labels if they are 2D (H,W)
            pred_set = (phats[i].view(-1) >= tau_i)
            label_vec = labels[i].view(-1)
            
            n_pos = label_vec.sum().item()
            if n_pos > 0:
                coverages.append((pred_set & label_vec).sum().item() / n_pos)
        
        # Calculate average coverage for the current 't'
        avg_coverage = np.mean(coverages) if coverages else 0

        # Adjust search range based on average coverage
        if avg_coverage >= target_coverage:
            low = mid
        else:
            high = mid
    
    return high # Return the upper bound of the search interval


# --- AA-CRC Helper Functions ---
def _compute_loss_part(y, y_pred_th):
    """
    Computes 1 - recall = 1 - (TP / P).
    Args:
        y (np.ndarray): Ground truth mask (H, W).
        y_pred_th (np.ndarray): Thresholded prediction mask (H, W).
    Returns:
        float: 1 - recall value.
    """
    tp = (y_pred_th * y).sum()
    pos = y.sum() + 1e-12 # Add epsilon to avoid division by zero
    return 1.0 - (tp / pos)


def _integrate_one_sample(y_i, y_pred_i, u_i, alpha, n, num_steps=30):
    """
    Approximates the integral ∫_{0}^{u_i} [ ell(x_i, y_i, u') - alpha ] du' using trapezoidal rule.
    Here ell = 1 - recall.

    Args:
        y_i (np.ndarray): Ground truth mask for one sample.
        y_pred_i (np.ndarray): Predicted probabilities for one sample.
        u_i (float): The upper limit of integration (predicted threshold).
        alpha (float): Desired risk level.
        n (int): Number of calibration samples.
        num_steps (int): Number of steps for trapezoidal integration.

    Returns:
        float: The approximated integral value.
    """
    if u_i <= 0.0:
        INF_BORN_INT = 100 # A large constant used in the original AA-CRC paper
        return -(INF_BORN_INT + u_i) * (alpha - 1.0 / n)

    # Create a grid of thresholds from 0 to u_i
    grid = np.linspace(0, u_i, num_steps)
    # Threshold predictions at each grid point
    y_pred_grid = (y_pred_i[np.newaxis, :, :] > grid[:, np.newaxis, np.newaxis]).astype(float)

    loss_array = []
    for step_idx in range(num_steps):
        # Calculate loss_part for each threshold
        loss_val = _compute_loss_part(y_i, y_pred_grid[step_idx])
        loss_array.append(loss_val - (alpha - 1.0 / n))

    loss_array = np.array(loss_array)
    step_size = u_i / (num_steps - 1)
    integral_val = np.trapz(loss_array, dx=step_size, axis=0) # Trapezoidal integration

    INF_BORN_INT = 100
    integral_val -= (INF_BORN_INT * (alpha - 1.0 / n)) # Adjustment term from AA-CRC
    return integral_val


def _I_vec_fast(y_list, y_pred_list, emb, theta, alpha, n, num_steps=30):
    """
    Vectorized computation of integral values for multiple samples.

    Args:
        y_list (list of np.ndarray): List of ground truth masks.
        y_pred_list (list of np.ndarray): List of predicted probabilities.
        emb (np.ndarray): Embeddings for each sample.
        theta (np.ndarray): Parameters of the linear model for thresholds.
        alpha (float): Desired risk level.
        n (int): Number of calibration samples.
        num_steps (int): Number of steps for trapezoidal integration.

    Returns:
        np.ndarray: Array of integral values for each sample.
    """
    # Compute predicted thresholds (u_i) from embeddings and theta
    us = emb @ theta
    INF_BORN_INT = 100
    us = np.maximum(us, -INF_BORN_INT) # Clamp lower bound

    results = []
    for i in range(len(y_list)):
        # Calculate integral for each sample
        val = _integrate_one_sample(y_list[i], y_pred_list[i], us[i], alpha, n, num_steps=num_steps)
        results.append(val)
    return np.array(results)


def J(theta, y, y_pred, emb, alpha, n, regularization=None, lambda_reg=0.01):
    """
    Objective function J(theta) for AA-CRC, to be minimized.
    This function represents the empirical risk plus an optional regularization term.

    Args:
        theta (np.ndarray): Parameters of the linear model.
        y (list of np.ndarray): Ground truth masks for calibration samples.
        y_pred (list of np.ndarray): Predicted probabilities for calibration samples.
        emb (np.ndarray): Embeddings for calibration samples.
        alpha (float): Desired risk level.
        n (int): Number of calibration samples.
        regularization (str, optional): Type of regularization ("ridge" or "lasso"). Defaults to None.
        lambda_reg (float, optional): Regularization strength. Defaults to 0.01.

    Returns:
        float: Value of the objective function.
    """
    try:
        integral_vals = _I_vec_fast(y, y_pred, emb, theta, alpha, n, num_steps=30)
        mean_val = np.mean(integral_vals)
        reg_term = 0.0
        if regularization == "ridge":
            reg_term = lambda_reg * np.sum(theta ** 2)
        elif regularization == "lasso":
            reg_term = lambda_reg * np.sum(np.abs(theta))
        return mean_val + reg_term
    except Exception as e:
        print(f"[J] Error: {e}")
        return 1e10 # Return a large value on error


def J_prime(theta, y, y_pred, emb, alpha, n, regularization=None, lambda_reg=0.01):
    """
    Approximates the gradient of the objective function J(theta) using finite differences.
    This is used by the `scipy.optimize.minimize` function.

    Args:
        theta (np.ndarray): Parameters of the linear model.
        y (list of np.ndarray): Ground truth masks for calibration samples.
        y_pred (list of np.ndarray): Predicted probabilities for calibration samples.
        emb (np.ndarray): Embeddings for calibration samples.
        alpha (float): Desired risk level.
        n (int): Number of calibration samples.
        regularization (str, optional): Type of regularization ("ridge" or "lasso"). Defaults to None.
        lambda_reg (float, optional): Regularization strength. Defaults to 0.01.

    Returns:
        np.ndarray: Approximate gradient vector.
    """
    eps = 1e-4 # Small perturbation for finite difference
    grad = np.zeros_like(theta)
    base_val = J(theta, y, y_pred, emb, alpha, n, regularization, lambda_reg)
    for i in range(len(theta)):
        theta_perturb = theta.copy()
        theta_perturb[i] += eps
        val_perturb = J(theta_perturb, y, y_pred, emb, alpha, n, regularization, lambda_reg)
        grad[i] = (val_perturb - base_val) / eps
    return grad

# --- SplineReg Helper Functions ---
# Differentiable Piecewise Linear Interpolation function
def piecewise_linear_interpolation(x, xp, fp):
    """
    Performs piecewise linear interpolation.
    Args:
        x (torch.Tensor): Input tensor (e.g., predicted tau).
        xp (torch.Tensor): Known x-coordinates (knots of the spline).
        fp (torch.Tensor): Known y-coordinates (TPR values at knots).
    Returns:
        torch.Tensor: Interpolated y-values (TPR).
    """
    # Ensure x is 1D or can be squeezed to 1D for searchsorted
    x_squeezed = x.squeeze(-1)

    # Find indices where x_squeezed would be inserted to maintain order
    indices = torch.searchsorted(xp, x_squeezed, right=True)
    
    # Clamp indices to valid range [1, len(xp)-1]
    # This handles values outside the range of xp by extrapolating from the nearest segment.
    indices = torch.clamp(indices, 1, len(xp) - 1)

    # Get x1, x2, y1, y2 for interpolation
    x1, x2 = xp[indices - 1], xp[indices]
    y1, y2 = fp[indices - 1], fp[indices]

    # Calculate slope and interpolate
    slope = (y2 - y1) / (x2 - x1 + 1e-8) # Add epsilon for numerical stability
    interpolated_y = y1 + slope * (x_squeezed - x1)
    
    return interpolated_y.unsqueeze(-1)


# Helper function to compact the curve
def compact_tpr_curve(taus, tpr_points):
    """
    Compacts a TPR curve by removing redundant points where the TPR value doesn't change.
    This creates "knots" for the piecewise linear interpolation.

    Args:
        taus (np.ndarray): Original threshold values.
        tpr_points (np.ndarray): Original TPR values corresponding to taus.

    Returns:
        tuple: (compact_taus, compact_tprs) or (None, None) if input is invalid.
    """
    if taus is None or len(taus) == 0:
        return None, None
    
    compact_taus = [taus[0]]
    compact_tprs = [tpr_points[0]]

    for i in range(1, len(tpr_points)):
        # Only add a point if the TPR value has changed from the last compacted point
        if tpr_points[i] != compact_tprs[-1]:
            compact_taus.append(taus[i])
            compact_tprs.append(tpr_points[i])
        # Always ensure the last point is included, even if TPR didn't change
        elif i == len(tpr_points) - 1 and (taus[i] != compact_taus[-1] or tpr_points[i] != compact_tprs[-1]):
            compact_taus.append(taus[i])
            compact_tprs.append(tpr_points[i])
            
    return np.array(compact_taus), np.array(compact_tprs)


# Function to calculate the ORIGINAL (full 101 points) TPR curve
def calculate_original_tpr_curve(phat_sample, label_sample, num_taus=101):
    """
    Calculates the True Positive Rate (TPR) curve for a single sample
    across a range of thresholds.

    Args:
        phat_sample (np.ndarray): Predicted probabilities for one sample (N_pixels).
        label_sample (np.ndarray): Ground truth labels for one sample (N_pixels).
        num_taus (int): Number of threshold points to evaluate.

    Returns:
        tuple: (taus, tpr_points) or (None, None) if no positive labels.
    """
    taus = np.linspace(0, 1, num_taus) # Original 101 points
    y = label_sample
    n_pos = y.sum()

    if n_pos == 0:
        return None, None
    
    tpr_points = []
    for tau in taus:
        pred = phat_sample >= tau
        # Avoid division by zero if n_pos is 0 (though checked above)
        tpr = (pred & (y == 1)).sum() / (n_pos + 1e-8)
        tpr_points.append(tpr)
    
    return taus, np.array(tpr_points)


# Function to calculate and compact the curve
def calculate_and_compact_tpr_curve(phat_sample, label_sample, num_taus=101):
    """
    Calculates the original TPR curve and then compacts it.

    Args:
        phat_sample (np.ndarray): Predicted probabilities for one sample.
        label_sample (np.ndarray): Ground truth labels for one sample.
        num_taus (int): Number of threshold points for the original curve.

    Returns:
        tuple: (compact_taus, compact_tprs) or (None, None).
    """
    taus_original, tpr_points_original = calculate_original_tpr_curve(phat_sample, label_sample, num_taus)
    if taus_original is None:
        return None, None

    compact_taus, compact_tprs = compact_tpr_curve(taus_original, tpr_points_original)
    return compact_taus, compact_tprs