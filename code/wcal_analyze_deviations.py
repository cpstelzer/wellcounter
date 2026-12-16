# -*- coding: utf-8 -*-
"""
Created on Tue Jul 18 15:15:33 2023

@author: Stelzer Lab

Scatter plots of the corrections in circle_detection_results.csv (written by
wcal_center_wells5.py), saved into the "output" subfolder of the calibration folder.

Usage:
    python wcal_analyze_deviations.py [folder]

Without a folder, paths.output_folder_base from wc_record_config.yaml is used.
"""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import yaml

RECORD_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wc_record_config.yaml")


def default_folder():
    """paths.output_folder_base from wc_record_config.yaml."""
    try:
        with open(RECORD_CONFIG, "r") as f:
            return yaml.safe_load(f)["paths"]["output_folder_base"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as e:
        raise SystemExit(f"No folder given, and paths.output_folder_base could not be read "
                         f"from {RECORD_CONFIG}: {e}")


parser = argparse.ArgumentParser(description="Scatter plots of the calibration corrections.")
parser.add_argument("folder", nargs="?",
                    help="Calibration folder with circle_detection_results.csv "
                         "(default: paths.output_folder_base in wc_record_config.yaml)")
args = parser.parse_args()
folder = args.folder or default_folder()

# Path to the CSV file
csv_file = os.path.join(folder, 'circle_detection_results.csv')

# Output directory for storing scatter plots
output_dir = os.path.join(folder, 'output')
os.makedirs(output_dir, exist_ok=True)

# Read the CSV file into a DataFrame
data = pd.read_csv(csv_file)

# Create scatter plot of plate vs. correctX
plt.figure()
plt.scatter(data['plate'], data['correctX'])
plt.xlabel('Plate')
plt.ylabel('Correct X')
plt.title('Plate vs. Correct X')

# Save the scatter plot
plt.savefig(os.path.join(output_dir, 'scatter_plot_correctX.png'))
plt.close()

# Create scatter plot of plate vs. correctY
plt.figure()
plt.scatter(data['plate'], data['correctY'])
plt.xlabel('Plate')
plt.ylabel('Correct Y')
plt.title('Plate vs. Correct Y')

# Save the scatter plot
plt.savefig(os.path.join(output_dir, 'scatter_plot_correctY.png'))
plt.close()

print(f"Scatter plots saved to {output_dir}")
