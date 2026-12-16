# -*- coding: utf-8 -*-
"""
Created on Mon Jul 17 10:28:37 2023

@author: Stelzer Lab

Detects the white calibration circle in each calibration image and calculates
the table correction (in cm) needed to center it. Results are written to
circle_detection_results.csv in the image folder; overlay images and heatmaps
go into its "output" subfolder.

Input: one image per well position, named <date>_<token>_plate<P>_well<W>.png,
as written by "wc_record_experiment.py --run_mode calibration". By default only
well 6 is evaluated: only well 6 shows the small calibration circle, and only
well 6 is used by wcal_update_tablepositions.py.

With --include-quick, the reduced JPEGs of "wc_record_experiment.py --run_mode
quick" are evaluated as well (the red reference overlay is removed first).

Usage:
    python wcal_center_wells5.py [folder] [--wells 6|all|1,2,...] [--include-quick] [--date YYYYMMDD]

Without a folder, paths.output_folder_base from wc_record_config.yaml is used.
"""

import argparse
import cv2
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import re
import yaml

RECORD_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wc_record_config.yaml")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
CALIBRATION_NAME = re.compile(r"^([^_]+)_([^_]+)_plate(\d+)_well(\d+)$")
QUICK_TOKEN = "quick"

# Width of a full camera frame in pixels; smaller images (quick mode) are scaled up to it
FULL_FRAME_PX = 4504


def find_calibration_images(folder_path, date=None, wells=None, include_quick=False):
    """Return (filename, date, plate, well) for every calibration image in the folder.

    wells: set of well numbers to keep (None = all).
    Stops if the folder holds images from more than one date, unless one
    date is chosen, so that old and new calibration sets are never mixed.
    """
    images = []
    skipped_quick = 0
    for image_file in sorted(os.listdir(folder_path)):
        stem, ext = os.path.splitext(image_file)
        if not os.path.isfile(os.path.join(folder_path, image_file)) or ext.lower() not in IMAGE_EXTENSIONS:
            continue
        match = CALIBRATION_NAME.match(stem)
        if not match:
            print(f"Skipping {image_file}: name is not <date>_<token>_plate<P>_well<W>")
            continue
        if match.group(2).lower() == QUICK_TOKEN and not include_quick:
            skipped_quick += 1  # from wc_record_experiment.py --run_mode quick
            continue
        well = int(match.group(4))
        if wells is not None and well not in wells:
            continue
        images.append((image_file, match.group(1), int(match.group(3)), well))
    if skipped_quick:
        print(f"Skipped {skipped_quick} quick-check images (use --include-quick to evaluate them).")

    dates = sorted({image_date for _, image_date, _, _ in images})
    if date:
        images = [image for image in images if image[1] == date]
        if not images:
            raise SystemExit(f"No calibration images from {date} in {folder_path} "
                             f"(dates found: {', '.join(dates) or 'none'}).")
    elif len(dates) > 1:
        raise SystemExit(f"{folder_path} contains calibration images from several dates "
                         f"({', '.join(dates)}). Choose one with --date YYYYMMDD, "
                         "or move the older images to another folder.")
    return images


def remove_red_overlay(image):
    """Paint over the red reference circle/cross that quick mode draws into its images."""
    b, g, r = [channel.astype(np.int16) for channel in cv2.split(image)]
    red = ((r > 150) & (g < 110) & (b < 110)).astype(np.uint8) * 255
    if not red.any():
        return image
    red = cv2.dilate(red, np.ones((5, 5), np.uint8))
    return cv2.inpaint(image, red, 7, cv2.INPAINT_TELEA)


def process_images(folder_path, date=None, wells=None, include_quick=False):
    images = find_calibration_images(folder_path, date, wells, include_quick)
    if not images:
        print(f"No calibration images found in {folder_path}")
        return

    output_folder = os.path.join(folder_path, "output")
    os.makedirs(output_folder, exist_ok=True)

    # X- and Y-coordinate of a perfectly centered well (full camera frame)
    center_ideal = np.array([2252, 2252])

    # Scaling factor pixels --> cm (full camera frame)
    px_to_cm = 1/1375.12

    # Correction values for each plate: {plate: {well: value}}
    correction_values_x = {}
    correction_values_y = {}
    detected, not_detected = 0, 0

    # Create a CSV file for storing the results in the same folder as the original images
    with open(os.path.join(folder_path, "circle_detection_results.csv"), "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["date", "plate", "well", "centerX", "centerY", "diameter", "correctX", "correctY", "detectionStatus"])

        for image_file, image_date, plate, well in images:
            # Load the image
            image_path = os.path.join(folder_path, image_file)
            image = cv2.imread(image_path)

            # Check if the image loading was successful
            if image is None:
                print(f"Failed to load image: {image_file}")
                csv_writer.writerow([image_date, plate, well, "", "", "", "", "", "LoadFailed"])
                not_detected += 1
                continue

            # Rotate the image 90° clockwise (necessary due to current camera mounting of the WELLCOUNTER!!!)
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

            # Reduced images (quick mode) are measured at a finer scale and then
            # converted to full-frame pixels; full frames are processed as before.
            size_factor = FULL_FRAME_PX / image.shape[1]

            # Scale down the image
            scale_percent = min(100, 20 * size_factor)  # 20 % of a full frame
            width = int(image.shape[1] * scale_percent / 100)
            height = int(image.shape[0] * scale_percent / 100)
            dim = (width, height)
            resized_image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
            resized_image = remove_red_overlay(resized_image)

            # Convert the image to grayscale
            gray = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

            # Perform thresholding
            _, threshold = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

            # Find contours in the thresholded image
            contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                print(f"No bright circle found in {image_file} (is the white cardboard in place?)")
                csv_writer.writerow([image_date, plate, well, "", "", "", "", "", "NotDetected"])
                not_detected += 1
                continue

            # Find the largest contour (assumed to be the circle)
            largest_contour = max(contours, key=cv2.contourArea)

            # Get the center and radius of the circle in full-frame pixels
            (x, y), radius = cv2.minEnclosingCircle(largest_contour)
            to_full = (100 / scale_percent) * size_factor
            center = np.array([int(x * to_full), int(y * to_full)])
            radius = int(radius * to_full)
            deviation = center_ideal - center
            correct = -1*(deviation * px_to_cm)

            # Draw the perimeter of the circle on the resized image
            output_image = resized_image.copy()
            cv2.circle(output_image, tuple(int(v / to_full) for v in center),
                       int(radius / to_full), (0, 255, 0), 2)

            # Save the output image with the detected perimeter
            output_filename = os.path.splitext(image_file)[0] + "_output.jpg"
            cv2.imwrite(os.path.join(output_folder, output_filename), output_image)

            # Write the results to the CSV file
            csv_writer.writerow([image_date, plate, well, center[0], center[1],
                                 radius * 2, round(correct[0], 3), round(correct[1], 3), "Detected"])
            detected += 1

            # Store the correction values for each plate
            correction_values_x.setdefault(plate, {})[well] = correct[0]
            correction_values_y.setdefault(plate, {})[well] = correct[1]

    print(f"Circle detected in {detected} images, not detected in {not_detected}.")

    # Generate heatmaps for X and Y correction values
    generate_heatmap(correction_values_x, "CorrectX", folder_path)
    generate_heatmap(correction_values_y, "CorrectY", folder_path)


def generate_heatmap(correction_values, title, folder_path):
    if not correction_values:
        print(f"No values for the {title} heatmap, skipped.")
        return

    # Plates are shown in columns of 6 (plates 1-6 in the first column, 7-12 in the second, ...)
    plates_per_column = 6
    num_cols = max(7, -(-max(correction_values) // plates_per_column))

    # Create a color map for the heatmap
    cmap = plt.cm.RdBu_r

    # Create a grid of subplots for heatmaps
    fig, axes = plt.subplots(plates_per_column, num_cols, figsize=(15, 10), squeeze=False)
    im = None

    for row_idx in range(plates_per_column):
        for col_idx in range(num_cols):
            ax = axes[row_idx][col_idx]
            # Set the title for each heatmap
            if row_idx == 0:
                ax.set_title(f"Plates {col_idx * plates_per_column + 1}-{(col_idx + 1) * plates_per_column}")

            plate_number = col_idx * plates_per_column + row_idx + 1
            if plate_number in correction_values:
                # Plot the heatmap for the corresponding plate (one value per well)
                values = [value for _, value in sorted(correction_values[plate_number].items())]
                im = ax.imshow([values], cmap=cmap, aspect='auto', vmin=-0.8, vmax=0.8)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                # Hide the empty subplot
                ax.axis('off')

    # Create a colorbar
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5)
    cbar.ax.set_ylabel('Correction Value')

    # Set the overall title for the heatmap figure
    fig.suptitle(title, fontsize=14)

    # Save the heatmap figure in the output folder
    output_folder = os.path.join(folder_path, "output")
    os.makedirs(output_folder, exist_ok=True)
    heatmap_filename = f"{title.lower()}_heatmap.png"
    heatmap_path = os.path.join(output_folder, heatmap_filename)
    plt.savefig(heatmap_path)
    plt.close()


def parse_wells(text):
    """'6' -> {6}, '1,2,6' -> {1, 2, 6}, 'all' -> None (no filter)."""
    if text.strip().lower() == "all":
        return None
    try:
        return {int(part) for part in text.split(",") if part.strip()}
    except ValueError:
        raise argparse.ArgumentTypeError(f"--wells must be 'all' or numbers like 6 or 1,2,6 (got {text!r})")


def default_folder():
    """paths.output_folder_base from wc_record_config.yaml."""
    try:
        with open(RECORD_CONFIG, "r") as f:
            return yaml.safe_load(f)["paths"]["output_folder_base"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as e:
        raise SystemExit(f"No folder given, and paths.output_folder_base could not be read "
                         f"from {RECORD_CONFIG}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect the calibration circle in each calibration image.")
    parser.add_argument("folder", nargs="?",
                        help="Folder with the calibration images "
                             "(default: paths.output_folder_base in wc_record_config.yaml)")
    parser.add_argument("--wells", type=parse_wells, default={6},
                        help="Wells to evaluate: 6 (default), 'all', or a list like 1,2,6")
    parser.add_argument("--include-quick", action="store_true",
                        help="Also evaluate quick-check images (wc_record_experiment.py --run_mode quick)")
    parser.add_argument("--date", help="Only use images from this date (YYYYMMDD)")
    args = parser.parse_args()

    folder_path = args.folder or default_folder()
    print(f"Processing calibration images in: {folder_path}")
    process_images(folder_path, args.date, args.wells, args.include_quick)
