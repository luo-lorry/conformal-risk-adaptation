import os
import random
import numpy as np
import torch
import argparse
from tqdm import tqdm
import pandas as pd

# Import all method runners
from src.methods.crc_method import run_crc_experiment
from src.methods.cra_method import run_cra_experiment
from src.methods.aa_crc_method import run_aa_crc_experiment
from src.methods.threshreg_method import run_threshreg_experiment
from src.methods.splinereg_method import run_splinereg_experiment

def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="Run comprehensive conformal prediction experiments.")
    parser.add_argument("--input_folder", type=str, default="./data/POLYPS",
                        help="Path to the folder containing data files (phat_sorted.npy, etc.).")
    parser.add_argument("--alpha_values", type=float, nargs='+', default=[0.05, 0.1, 0.2],
                        help="List of alpha values to run experiments for.")
    parser.add_argument("--n_repeats", type=int, default=20,
                        help="Number of times to repeat the experiment with different data splits.")
    parser.add_argument("--train_ratio", type=float, default=0.3,
                        help="Fraction of data for training NN-based methods (AA-CRC, ThreshReg, SplineReg).")
    parser.add_argument("--calib_ratio", type=float, default=0.2,
                        help="Fraction of data for calibration (remaining data is test).")
    parser.add_argument("--n_strat_groups", type=int, default=5,
                        help="Number of stratification groups for CRA and stratified CRC.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--skip_aa_crc", action="store_true", help="Skip AA-CRC experiments (computationally intensive).")
    parser.add_argument("--skip_threshreg", action="store_true", help="Skip ThreshReg experiments.")
    parser.add_argument("--skip_splinereg", action="store_true", help="Skip SplineReg experiments.")

    args = parser.parse_args()

    set_seed(args.seed)

    input_folder = args.input_folder
    alpha_values = args.alpha_values
    n_repeats = args.n_repeats
    train_ratio = args.train_ratio
    calib_ratio = args.calib_ratio
    n_strat_groups = args.n_strat_groups

    results_folder = os.path.join(input_folder, 'results')
    os.makedirs(results_folder, exist_ok=True)

    # Load data
    print(f"Loading data from {input_folder}...")
    phat_sorted_path = os.path.join(input_folder, 'phat_sorted.npy')
    phat_calibrated_path = os.path.join(input_folder, 'phat_calibrated.npy')
    label_sorted_path = os.path.join(input_folder, 'label_sorted.npy')
    images_path = os.path.join(input_folder, 'test_images_tensor.npy') # Used by NN-based methods

    if not os.path.exists(phat_sorted_path): raise FileNotFoundError(f"File not found: {phat_sorted_path}")
    if not os.path.exists(phat_calibrated_path): print(f"Warning: {phat_calibrated_path} not found. CRA will use raw phat.")
    if not os.path.exists(label_sorted_path): raise FileNotFoundError(f"File not found: {label_sorted_path}")
    
    phat_raw = np.load(phat_sorted_path).astype(np.float32)
    phat_cal = np.load(phat_calibrated_path).astype(np.float32) if os.path.exists(phat_calibrated_path) else phat_raw
    labels = np.load(label_sorted_path).astype(bool)

    # For methods requiring images, load them. If not present, create synthetic ones.
    if not os.path.exists(images_path):
        print(f"Warning: Image file {images_path} not found. Generating synthetic images for NN-based methods.")
        n_samples = phat_raw.shape[0]
        # Assuming typical image size for ResNet input (e.g., 224x224)
        synthetic_images = np.random.rand(n_samples, 3, 224, 224).astype(np.float32)
        # np.save(images_path, synthetic_images) # Optionally save them
        images = synthetic_images
    else:
        images = np.load(images_path).astype(np.float32)

    n_total_samples = phat_raw.shape[0]
    
    all_alpha_results = {}

    for alpha in alpha_values:
        print(f"\n{'=' * 50}\nRunning experiments for α={alpha:.2f}\n{'=' * 50}")
        
        # Initialize results storage for this alpha value
        all_repeats_results = {
            'CRC': {'coverage': [], 'gap': [], 'precision': [], 'size': []},
            'CRC_stratified': {'coverage': [], 'gap': [], 'precision': [], 'size': []},
            'CRA': {'coverage': [], 'gap': [], 'precision': [], 'size': []},
            'AA-CRC': {'coverage': [], 'gap': [], 'precision': [], 'size': []},
            'ThreshReg': {'coverage': [], 'gap': [], 'precision': [], 'size': []},
            'SplineReg': {'coverage': [], 'gap': [], 'precision': [], 'size': []}
        }

        for repeat in tqdm(range(n_repeats), desc=f"Running repeats for α={alpha:.2f}"):
            # Data split: train, calibration, test
            perm = np.random.permutation(n_total_samples)
            
            n_train_nn = int(n_total_samples * train_ratio) # For NN training
            n_calib_nn = int(n_total_samples * calib_ratio) # For NN calibration (AA-CRC, ThreshReg, SplineReg)
            n_test = n_total_samples - n_train_nn - n_calib_nn

            # Ensure there's enough data for each split
            if n_train_nn < 1 or n_calib_nn < 1 or n_test < 1:
                print(f"Warning: Not enough samples for split with train_ratio={train_ratio}, calib_ratio={calib_ratio}. Skipping repeat {repeat+1}.")
                continue

            train_indices_nn = perm[:n_train_nn]
            calib_indices_nn = perm[n_train_nn : n_train_nn + n_calib_nn]
            test_indices = perm[n_train_nn + n_calib_nn :]

            # For CRC/CRA, the "train" part is usually just the calibration set,
            # so we combine NN train and NN calib for their calibration.
            # This is a common practice when methods don't have a separate NN training phase.
            calib_indices_crc_cra = perm[:n_train_nn + n_calib_nn] # Use a larger calibration set for these
            
            # --- Run CRC (Standard) ---
            crc_results = run_crc_experiment(
                phat_raw, labels, calib_indices_crc_cra, test_indices, alpha, use_stratification=False
            )
            if crc_results:
                for key in crc_results: all_repeats_results['CRC'][key].extend(crc_results[key])
            
            # --- Run CRC (Stratified) ---
            crc_strat_results = run_crc_experiment(
                phat_raw, labels, calib_indices_crc_cra, test_indices, alpha, use_stratification=True, n_groups=n_strat_groups
            )
            if crc_strat_results:
                for key in crc_strat_results: all_repeats_results['CRC_stratified'][key].extend(crc_strat_results[key])

            # --- Run CRA ---
            cra_results = run_cra_experiment(
                phat_cal, labels, calib_indices_crc_cra, test_indices, alpha, n_groups=n_strat_groups
            )
            if cra_results:
                for key in cra_results: all_repeats_results['CRA'][key].extend(cra_results[key])

            # --- Run AA-CRC (computationally intensive) ---
            if not args.skip_aa_crc:
                aa_crc_results = run_aa_crc_experiment(
                    phat_raw, labels, images, train_indices_nn, calib_indices_nn, test_indices, alpha, results_folder
                )
                if aa_crc_results:
                    for key in aa_crc_results: all_repeats_results['AA-CRC'][key].extend(aa_crc_results[key])
                if torch.cuda.is_available(): torch.cuda.empty_cache() # Clear CUDA cache

            # --- Run ThreshReg ---
            if not args.skip_threshreg:
                threshreg_results = run_threshreg_experiment(
                    phat_raw, labels, images, train_indices_nn, calib_indices_nn, test_indices, alpha
                )
                if threshreg_results:
                    for key in threshreg_results: all_repeats_results['ThreshReg'][key].extend(threshreg_results[key])
                if torch.cuda.is_available(): torch.cuda.empty_cache() # Clear CUDA cache

            # --- Run SplineReg ---
            if not args.skip_splinereg:
                splinereg_results = run_splinereg_experiment(
                    phat_raw, labels, images, train_indices_nn, calib_indices_nn, test_indices, alpha, results_folder
                )
                if splinereg_results:
                    for key in splinereg_results: all_repeats_results['SplineReg'][key].extend(splinereg_results[key])
                if torch.cuda.is_available(): torch.cuda.empty_cache() # Clear CUDA cache
            
            # Print intermediate summary for the current repeat
            # print(f"\nRepeat {repeat+1} Summary for alpha={alpha:.2f}:")
            # for method_name, res_list in all_repeats_results.items():
            #     if len(res_list['coverage']) > 0:
            #         print(f"  {method_name}: Coverage={np.mean(res_list['coverage']):.4f}, Gap={np.mean(res_list['gap']):.4f}")

        # Aggregate and print final results for this alpha
        summary_data = []
        for method_name, res_list in all_repeats_results.items():
            if len(res_list['coverage']) > 0:
                avg_coverage = np.mean(res_list['coverage'])
                std_coverage = np.std(res_list['coverage'])
                avg_gap = np.mean(res_list['gap'])
                std_gap = np.std(res_list['gap'])
                avg_precision = np.mean(res_list['precision'])
                std_precision = np.std(res_list['precision'])
                avg_size = np.mean(res_list['size'])
                std_size = np.std(res_list['size'])
                summary_data.append({
                    'Method': method_name,
                    'Avg Coverage': f"{avg_coverage:.4f} ({std_coverage:.4f})",
                    'Avg Gap': f"{avg_gap:.4f} ({std_gap:.4f})",
                    'Avg Precision': f"{avg_precision:.4f} ({std_precision:.4f})",
                    'Avg Size': f"{avg_size:.4f} ({std_size:.4f})",
                    'Num Samples': len(res_list['coverage'])
                })
            else:
                summary_data.append({
                    'Method': method_name,
                    'Avg Coverage': 'N/A', 'Avg Gap': 'N/A',
                    'Avg Precision': 'N/A', 'Avg Size': 'N/A',
                    'Num Samples': 0
                })
        
        df_summary = pd.DataFrame(summary_data)
        print(f"\n--- Final Summary for α={alpha:.2f} ---")
        print(df_summary.to_string(index=False))
        
        all_alpha_results[alpha] = all_repeats_results # Store raw results for potential further analysis

    print("\nAll experiments completed.")
    # You can also save all_alpha_results to a file if needed
    # np.save(os.path.join(results_folder, 'all_experiment_results.npy'), all_alpha_results)

if __name__ == "__main__":
    main()