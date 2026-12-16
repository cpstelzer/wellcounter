# -*- coding: utf-8 -*-
"""
Wellcounter acquisition module (Modified Version 10, dual saving: PNG + JPEG)

This software is part of the following publication:
"Wellcounter: Automated High-Throughput Phenotyping for Aquatic Microinvertebrates"
Methods in Ecology and Evolution

The latest version can be found at https://github.com/cpstelzer/wellcounter

Description:
This script automates the process of recording experimental data with the WELLCOUNTER.
This modified version incorporates:
- Configuration via YAML
- Organized folder structure
- Batch number integrated into folder and file names
- Option in config: save_mode = "full" | "sample3"
- PNG reference images (few or all, depending on save_mode)
- JPEG export of *all frames* into subfolder (parallelized)
- Optional calibration mode (--run_mode calibration): one PNG per visited
  position, stored directly in output_folder_base (no subfolders), as input
  for the wcal_ calibration scripts. By default it follows the full path over
  all wells (wellpositions_all.csv), because the table drift builds up along
  that path. The normal recording is not affected.
- Optional quick-check mode (--run_mode quick): one reduced JPEG per visited
  position (by default all wells), with the expected well outline drawn in,
  stored in one folder, to check the well positions by eye.

Usage:
    python wc_record_experiment.py                         # normal experiment recording
    python wc_record_experiment.py --run_mode calibration  # calibration image set
    python wc_record_experiment.py --run_mode quick        # quick check of all positions
    python wc_record_experiment.py --run_mode <calibration|quick> --positions <csv>

Author: Claus-Peter Stelzer
Date: 2025-02-07
Modification Date: 2025-10-02
Calibration mode added: 2026-11-04
Camera frame rate fixed to acquisition.fps: 2026-11-04
"""

import argparse
import csv
import re
import serial
import time
import cv2
import os
import yaml
import traceback
import numpy as np
from pypylon import pylon
from datetime import datetime, date
import math
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Global Hardware and Movement Parameters ---
ser = serial.Serial()
ser.baudrate = 9600
ser.port = 'COM4'
portName = "COM5"
relayNum = "1"
numato = serial.Serial(portName, 19200, timeout=1)
command_delay = 0.5
speed = 1.6
acceleration = 1
prev_position = (0, 0)

# --- Configuration Loading ---
def load_config(config_path="wc_record_config.yaml"):
    print(f"Loading configuration from: {config_path}")
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("Configuration loaded successfully.")
        return config
    except FileNotFoundError:
        print(f"FATAL ERROR: Configuration file not found at {config_path}")
        exit(1)
    except yaml.YAMLError as e:
        print(f"FATAL ERROR: Failed to parse configuration file: {e}")
        exit(1)

# --- XY Table Control Functions ---
def send_gcode_command(command):
    ser.write(command.encode('utf-8'))
    ser.readline()
    time.sleep(command_delay)

def move_to_position(x, y):
    gcode_command = f"G1 X{x} Y{y}\n"
    send_gcode_command(gcode_command)
    ser.readline()
    time.sleep(command_delay)
    global prev_position
    distance = math.sqrt((x - prev_position[0]) ** 2 + (y - prev_position[1]) ** 2)
    print(f"Previous position: {prev_position[0]}, {prev_position[1]}")
    print(f"New position: {x}, {y}")
    print(f"Distance to travel: {distance:.2f}")
    traveling_delay = distance / speed + (speed / acceleration)
    print(f"Traveling delay: {traveling_delay:.2f}s\n")
    time.sleep(traveling_delay)
    prev_position = (x, y)
    time.sleep(2)

# --- Core Acquisition and Saving Function ---
def acquire_and_save_frames(executor, config, run_folder_path, current_date_str, batch, plate, well):
    print(f"--- Starting Frame Acquisition for Batch {batch}, Plate {plate}, Well {well} ---")
    print(f"Outputting to folder: {run_folder_path}")

    duration = config['acquisition']['duration_sec']
    fps = config['acquisition']['fps']
    exposure = config['acquisition']['exposure_us']
    total_frames_to_record = int(duration * fps)

    save_mode = config['output'].get('save_mode', 'full')
    png_compression = config['output'].get('png_compression', 1)
    save_jpg = config['output'].get('save_jpg', False)
    jpg_quality = config['output'].get('jpg_quality', 90)
    jpg_subfolder = config['output'].get('jpg_subfolder', 'jpg')

    # Ensure JPEG subfolder exists
    jpg_folder_path = os.path.join(run_folder_path, jpg_subfolder)
    if save_jpg:
        os.makedirs(jpg_folder_path, exist_ok=True)

    print(f"Recording {total_frames_to_record} frames, mode: {save_mode}, "
          f"PNG refs + {'JPEG for all' if save_jpg else 'no JPEG'}")

    # Determine which frames to save as PNG
    if save_mode == "sample3":
        save_indices = {0, total_frames_to_record // 2, total_frames_to_record - 1}
    else:
        save_indices = set(range(total_frames_to_record))  # all frames

    log_data = []
    camera = None
    try:
        camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        camera.Open()
        camera.ExposureTime.SetValue(exposure)

        # Run the camera at the configured frame rate; without this it free-runs
        # at its maximum (about 26.5 fps with the current settings).
        camera.AcquisitionFrameRateEnable.SetValue(True)
        camera.AcquisitionFrameRate.SetValue(fps)
        camera_fps = camera.ResultingFrameRate.GetValue()
        if abs(camera_fps - fps) > 0.05:
            print(f"WARNING: the camera can only reach {camera_fps:.2f} fps, not {fps} fps.")

        print(f"Acquiring {total_frames_to_record} frames over {duration}s at {fps} FPS "
              f"(camera: {camera_fps:.2f} fps)...")
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        
        futures = {}

        for frame_count in range(total_frames_to_record):
            loop_iter_start_time = time.perf_counter()
            log_entry = {}
            
            grabResult = None
            try:
                grab_start_time = time.perf_counter()
                grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
                grab_end_time = time.perf_counter()
                log_entry["frame_grab_time_ms"] = (grab_end_time - grab_start_time) * 1000

                if grabResult.GrabSucceeded():
                    frame_image = grabResult.Array
                    pylon_frame_id = grabResult.GetBlockID() if hasattr(grabResult, "GetBlockID") else "N/A"

                    # Build base filename (no extension)
                    base_filename = (f"{current_date_str}_batch{batch}_plate{plate}_well{well}_"
                                     f"f{frame_count:05d}_fps{int(fps)}")

                    # --- PNG saving (only selected frames) ---
                    if frame_count in save_indices:
                        png_filename = base_filename + ".png"
                        png_path = os.path.join(run_folder_path, png_filename)
                        future = executor.submit(
                            cv2.imwrite, png_path, frame_image,
                            [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
                        )
                        futures[future] = png_path
                        log_entry["png_output"] = png_path
                    else:
                        log_entry["png_output"] = "discarded"

                    # --- JPEG saving (all frames, if enabled) ---
                    if save_jpg:
                        jpg_filename = base_filename + ".jpg"
                        jpg_path = os.path.join(jpg_folder_path, jpg_filename)
                        future = executor.submit(
                            cv2.imwrite, jpg_path, frame_image,
                            [cv2.IMWRITE_JPEG_QUALITY, jpg_quality]
                        )
                        futures[future] = jpg_path
                        log_entry["jpg_output"] = jpg_path
                    else:
                        log_entry["jpg_output"] = "disabled"

                    log_entry["timestamp"] = datetime.now().isoformat()
                    log_entry["frame_count"] = frame_count
                    log_entry["pylon_frame_id"] = pylon_frame_id
                else:
                    print(f"Frame {frame_count} grab failed: {grabResult.GetErrorDescription()}")
            
            finally:
                if grabResult:
                    grabResult.Release()
            
            loop_iter_end_time = time.perf_counter()
            log_entry["total_loop_iteration_time_ms"] = (loop_iter_end_time - loop_iter_start_time) * 1000
            log_data.append(log_entry)

        print("Finished acquisition loop. Waiting for file saving to complete...")
        
        saved_count, error_count = 0, 0
        for future in as_completed(futures):
            try:
                future.result()
                saved_count += 1
            except Exception as e:
                print(f"ERROR saving frame {futures[future]}: {e}")
                error_count += 1
        print(f"Successfully saved {saved_count} image files with {error_count} errors.")

        log_file_path = os.path.join(run_folder_path, config['paths']['log_filename'])
        pd.DataFrame(log_data).to_csv(log_file_path, index=False)
        print(f"Detailed metadata log saved to: {log_file_path}")
        
        return {'status': 'success' if error_count == 0 else 'error', 'frames_saved': saved_count, 'fps_setting': fps}

    except Exception as e:
        print(f"FATAL ERROR during acquisition for well {well}: {e}")
        traceback.print_exc()
        return {'status': 'failed', 'frames_saved': 0, 'fps_setting': fps}
    
    finally:
        if camera and camera.IsGrabbing(): camera.StopGrabbing()
        if camera and camera.IsOpen(): camera.Close()
        print("--- Camera released ---")

# --- Logging Functions ---
def initialize_summary_log(log_path):
    if not os.path.exists(log_path):
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "datetime", "batch", "plate", "well",
                "status", "frames_saved", "fps_setting", "run_folder"
            ])
        print(f"Initialized experiment summary log: {log_path}")

def append_to_summary_log(log_path, batch, plate, well, results, run_folder):
    try:
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                batch, plate, well,
                results.get('status', 'failed'),
                results.get('frames_saved', 0),
                results.get('fps_setting', 0),
                run_folder
            ])
    except Exception as e:
        print(f"Error writing to summary log {log_path}: {e}")

# --- Main Execution Block ---
def main(csv_file, batch, config):
    start_time = time.time()
    
    base_output_dir = config['paths']['output_folder_base']
    summary_log_path = os.path.join(base_output_dir, config['paths']['experiment_summary_log_filename'])
    initialize_summary_log(summary_log_path)

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        try:
            ser.open()
            ser.readline()
            send_gcode_command("$x\n")

            with open(csv_file, "r") as file:
                reader = csv.reader(file)
                next(reader)

                current_date_str = date.today().strftime("%Y%m%d")

                for row in reader:
                    plate, well, originX, originY = row
                    x, y = float(originX), float(originY)
                    
                    print(f"\n================ PROCESSING BATCH {batch}, PLATE: {plate}, WELL: {well} ================")
                    
                    run_folder_name = f"{current_date_str}_batch{batch}_plate{plate}_well{well}"
                    run_folder_path = os.path.join(base_output_dir, run_folder_name)
                    os.makedirs(run_folder_path, exist_ok=True)
                    
                    move_to_position(x, y)
                    time.sleep(0.5)
                    
                    numato.write(f"relay on {relayNum}\n\r".encode())
                    print(f"Relay {relayNum} is ON")
                    time.sleep(0.1)
                    
                    results = acquire_and_save_frames(executor, config, run_folder_path, current_date_str, batch, plate, well)
                    
                    numato.write(f"relay off {relayNum}\n\r".encode())
                    print(f"Relay {relayNum} is OFF")
                    
                    append_to_summary_log(summary_log_path, batch, plate, well, results, run_folder_path)

            move_to_position(-0.02, -0.75) # drift-compensated origin

        except Exception as e:
            print(f"An error occurred in the main loop: {e}")
            traceback.print_exc()
        
        finally:
            if ser.is_open:
                ser.close()
            print("Serial port closed.")

    end_time = time.time()
    execution_time = end_time - start_time
    hours, rem = divmod(execution_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"\nTotal running time: {int(hours):02}:{int(minutes):02}:{int(seconds):02}")

# =====================================================================
# --- Single-Image Modes (--run_mode calibration | quick) ---
# One image per visited position, all written flat into one folder (no subfolders).
#   calibration: full-size PNG in output_folder_base, named
#                <date>_calib_plate<P>_well<W>.png (input of wcal_center_wells5.py)
#   quick:       reduced JPEG with the expected well outline drawn in, named
#                <date>_quick_plate<P>_well<W>.jpg, to check the positions by eye
# Nothing in this section is used by the normal experiment recording above.
# =====================================================================
SINGLE_IMAGE_HOME_POSITION = (-0.02, -0.75)  # same parking position as main()
SINGLE_IMAGE_MODES = {
    'calibration': {
        'file_token': "calib",
        # Full path over all wells (not just well 6): the table drift builds up along
        # this path, so calibration must follow the same path as an experiment.
        'default_positions': "C:/CodeLab/wellcounter/code/wellpositions_all.csv",
    },
    'quick': {
        'file_token': "quick",
        'default_positions': "C:/CodeLab/wellcounter/code/wellpositions_all_driftcompensated.csv",
    },
}
CALIBRATION_BRIGHT_LEVEL = 200              # same threshold as wcal_center_wells5.py
CALIBRATION_MIN_BRIGHT_FRACTION = 0.02      # below this, warn that the white circle is missing
                                            # (white circle covers ~6% of the frame, Nov 2026)
SINGLE_IMAGE_NAME = re.compile(
    r"^([^_]+)_([^_]+)_plate\d+_well\d+\.(png|jpe?g|tiff?|bmp)$", re.IGNORECASE)
SINGLE_IMAGE_LOG_COLUMNS = [
    "datetime", "plate", "well", "X", "Y", "positions_file",
    "image_file", "status", "mean_intensity", "bright_fraction"
]

def get_single_image_settings(config, run_mode, positions_override=None):
    """Settings for calibration or quick mode, from the config block of the same name."""
    block = config.get(run_mode) or {}
    settings = {
        'run_mode': run_mode,
        'file_token': SINGLE_IMAGE_MODES[run_mode]['file_token'],
        'positions_csv': (positions_override or block.get('positions_csv')
                          or SINGLE_IMAGE_MODES[run_mode]['default_positions']),
        'settle_sec': float(block.get('settle_sec', 1.0)),
        'discard_frames': int(block.get('discard_frames', 2)),
        'exposure_us': block.get('exposure_us') or config['acquisition']['exposure_us'],
        'log_filename': block.get('log_filename') or f"{run_mode}_log.csv",
    }
    if run_mode == 'calibration':
        settings.update({
            'output_dir': config['paths']['output_folder_base'],
            'extension': "png",
            'png_compression': config['output'].get('png_compression', 1),
        })
    else:
        current_date_str = date.today().strftime("%Y%m%d")
        settings.update({
            'output_dir': (block.get('output_folder')
                           or os.path.join(config['paths']['output_folder_base'], f"quickcheck_{current_date_str}")),
            'extension': "jpg",
            'jpg_quality': config['output'].get('jpg_quality', 90),
            'scale_percent': float(block.get('scale_percent', 25)),
            'draw_reference': bool(block.get('draw_reference', True)),
            'reference_radius_px': float(block.get('reference_radius_px', 2200)),
        })
    return settings

def find_other_image_dates(output_dir, current_date_str, file_token=None):
    """Dates of single-image files in output_dir that were not taken today.

    With file_token=None every <date>_<token>_plate<P>_well<W> image counts
    (wcal_center_wells5.py would pick up all of them).
    """
    dates = set()
    if os.path.isdir(output_dir):
        for name in os.listdir(output_dir):
            match = SINGLE_IMAGE_NAME.match(name)
            if match and match.group(1) != current_date_str:
                if file_token is None or match.group(2).lower() == file_token:
                    dates.add(match.group(1))
    return sorted(dates)

def grab_single_frame(settings):
    """Open the camera, throw away the first frames and return the next one (None on failure)."""
    camera = None
    try:
        camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        camera.Open()
        camera.ExposureTime.SetValue(settings['exposure_us'])
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

        # Throw away the first frames, so the saved one is fully exposed with the light on.
        frame_image = None
        successful_grabs = 0
        attempts = 0
        max_attempts = settings['discard_frames'] + 5
        while frame_image is None and attempts < max_attempts:
            attempts += 1
            grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            try:
                if grabResult.GrabSucceeded():
                    successful_grabs += 1
                    if successful_grabs > settings['discard_frames']:
                        frame_image = grabResult.Array
                else:
                    print(f"Frame grab failed: {grabResult.GetErrorDescription()}")
            finally:
                grabResult.Release()

        if frame_image is None:
            print(f"ERROR: no usable frame after {attempts} attempts.")
        return frame_image

    except Exception as e:
        print(f"FATAL ERROR during image acquisition: {e}")
        traceback.print_exc()
        return None

    finally:
        if camera and camera.IsGrabbing(): camera.StopGrabbing()
        if camera and camera.IsOpen(): camera.Close()
        print("--- Camera released ---")

def save_calibration_image(frame_image, image_path, settings):
    """Full-size PNG, plus a warning if the white calibration circle seems to be missing."""
    if not cv2.imwrite(image_path, frame_image,
                       [cv2.IMWRITE_PNG_COMPRESSION, settings['png_compression']]):
        print(f"ERROR: could not write {image_path}")
        return {'status': 'failed'}

    mean_intensity = float(frame_image.mean())
    bright_fraction = np.count_nonzero(frame_image >= CALIBRATION_BRIGHT_LEVEL) / frame_image.size
    print(f"Saved {os.path.basename(image_path)} "
          f"(mean intensity {mean_intensity:.1f}, bright area {bright_fraction:.1%})")
    if bright_fraction < CALIBRATION_MIN_BRIGHT_FRACTION:
        print("WARNING: hardly any bright pixels in this image. "
              "Is the white cardboard in place and the light on?")
    return {'status': 'success',
            'mean_intensity': round(mean_intensity, 2),
            'bright_fraction': round(float(bright_fraction), 4)}

def save_quick_image(frame_image, image_path, settings):
    """Reduced JPEG; optionally with the expected well outline (red) and image center (cross)."""
    scale = settings['scale_percent'] / 100
    image = frame_image
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if settings['draw_reference']:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        thickness = max(2, round(width / 200))   # stays visible in small thumbnails
        cross = max(10, width // 30)
        red = (0, 0, 255)
        cv2.circle(image, center, int(round(settings['reference_radius_px'] * scale)), red, thickness)
        cv2.line(image, (center[0] - cross, center[1]), (center[0] + cross, center[1]), red, thickness)
        cv2.line(image, (center[0], center[1] - cross), (center[0], center[1] + cross), red, thickness)

    if not cv2.imwrite(image_path, image, [cv2.IMWRITE_JPEG_QUALITY, settings['jpg_quality']]):
        print(f"ERROR: could not write {image_path}")
        return {'status': 'failed'}

    mean_intensity = float(frame_image.mean())
    print(f"Saved {os.path.basename(image_path)} (mean intensity {mean_intensity:.1f})")
    return {'status': 'success', 'mean_intensity': round(mean_intensity, 2)}

def initialize_single_image_log(log_path):
    if not os.path.exists(log_path):
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(SINGLE_IMAGE_LOG_COLUMNS)
        print(f"Initialized log: {log_path}")

def append_to_single_image_log(log_path, plate, well, x, y, positions_csv, image_file, results):
    try:
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                plate, well, x, y,
                os.path.abspath(positions_csv),
                image_file,
                results.get('status', 'failed'),
                results.get('mean_intensity', ''),
                results.get('bright_fraction', '')
            ])
    except Exception as e:
        print(f"Error writing to log {log_path}: {e}")

def run_single_image_tour(settings):
    """Visit every position in the positions file and take one image there."""
    start_time = time.time()

    run_mode = settings['run_mode']
    positions_csv = settings['positions_csv']
    output_dir = settings['output_dir']
    save_image = save_calibration_image if run_mode == 'calibration' else save_quick_image
    log_path = os.path.join(output_dir, settings['log_filename'])
    initialize_single_image_log(log_path)
    current_date_str = date.today().strftime("%Y%m%d")
    saved, failed = 0, 0

    try:
        ser.open()
        ser.readline()
        send_gcode_command("$x\n")

        with open(positions_csv, "r") as file:
            reader = csv.reader(file)
            next(reader)

            for row in reader:
                if not row:
                    continue
                plate, well, posX, posY = row
                x, y = float(posX), float(posY)

                print(f"\n================ {run_mode.upper()}, PLATE: {plate}, WELL: {well} ================")

                image_file = (f"{current_date_str}_{settings['file_token']}"
                              f"_plate{plate}_well{well}.{settings['extension']}")
                image_path = os.path.join(output_dir, image_file)

                move_to_position(x, y)
                time.sleep(0.5)

                numato.write(f"relay on {relayNum}\n\r".encode())
                print(f"Relay {relayNum} is ON")
                try:
                    time.sleep(settings['settle_sec'])
                    frame_image = grab_single_frame(settings)
                finally:
                    numato.write(f"relay off {relayNum}\n\r".encode())
                    print(f"Relay {relayNum} is OFF")

                if frame_image is None:
                    results = {'status': 'failed'}
                else:
                    results = save_image(frame_image, image_path, settings)

                if results['status'] == 'success':
                    saved += 1
                else:
                    failed += 1
                append_to_single_image_log(log_path, plate, well, posX, posY,
                                           positions_csv, image_file, results)

        move_to_position(*SINGLE_IMAGE_HOME_POSITION)

    except Exception as e:
        print(f"An error occurred in the {run_mode} loop: {e}")
        traceback.print_exc()

    finally:
        if ser.is_open:
            ser.close()
        print("Serial port closed.")

    print(f"\n{run_mode.capitalize()} images: {saved} saved, {failed} failed, in {output_dir}")
    if run_mode == 'calibration':
        print("Next steps: wcal_center_wells5.py -> wcal_update_tablepositions.py "
              "-> wcal_calculate_all_wellpositions.py")
    else:
        print("Open the folder with large thumbnails and check that each well's rim "
              "lines up with the red circle.")

    execution_time = time.time() - start_time
    hours, rem = divmod(execution_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"\nTotal running time: {int(hours):02}:{int(minutes):02}:{int(seconds):02}")

def start_single_image_run(config, run_mode, positions_override=None):
    """Checks and checklist before a calibration or quick-check run."""
    settings = get_single_image_settings(config, run_mode, positions_override)
    positions_csv = settings['positions_csv']
    output_dir = settings['output_dir']

    if not os.path.isfile(positions_csv):
        print(f"FATAL ERROR: positions file not found: {positions_csv}")
        return
    os.makedirs(output_dir, exist_ok=True)

    # Calibration: any older image set would be picked up by wcal_center_wells5.py.
    # Quick: only older quick-check images would get mixed up with the new ones.
    other_dates = find_other_image_dates(
        output_dir, date.today().strftime("%Y%m%d"),
        None if run_mode == 'calibration' else settings['file_token'])
    if other_dates:
        print(f"\nWARNING: {output_dir} already contains {run_mode} images from "
              f"{', '.join(other_dates)}.")
        if run_mode == 'calibration':
            print("Mixing calibration sets in one folder can apply old corrections. "
                  "Consider setting output_folder_base to a new folder.")
        answer = input("Type 'y' to write into this folder anyway, or press return to abort: ")
        if answer.strip().lower() != 'y':
            print(f"{run_mode.capitalize()} run aborted.")
            return

    print(f"\n=== {run_mode.upper()} MODE ===")
    print(f"Positions file: {positions_csv}")
    print(f"Images go to:   {output_dir}")
    if run_mode == 'calibration':
        cardboard = "3) White cardboard for alignment is IN PLACE behind the ring illumination\n"
    else:
        cardboard = ("3) White cardboard: in place to see the white circle, "
                     "or removed to see the wells as in an experiment\n")
    input("Please ensure that:\n"
          "1) Plates are in their correct positions, and lids have been removed\n"
          "2) Plates in columns 3-5 have been pushed to the left\n"
          + cardboard +
          "4) CONUCON and Pylon Viewer are closed\n"
          "5) All the lights in the room are turned off\n"
          "(Press return to continue)\n")
    run_single_image_tour(settings)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Record an experiment with the WELLCOUNTER, or take one image per well position.")
    parser.add_argument(
        "--run_mode", choices=["experiment", "calibration", "quick"], default="experiment",
        help="'experiment' (default): normal recording, one subfolder per well. "
             "'calibration': one full-size PNG per visited position, stored directly in "
             "output_folder_base, for the wcal_ scripts. "
             "'quick': one reduced JPEG per visited position with the expected well outline, "
             "stored in one folder, to check the positions by eye.")
    parser.add_argument(
        "--positions", default=None,
        help="Calibration and quick mode only: positions CSV to visit "
             "(default: positions_csv in the calibration / quick block of wc_record_config.yaml).")
    args = parser.parse_args()
    if args.positions and args.run_mode == "experiment":
        parser.error("--positions can only be used with --run_mode calibration or quick")
    return args

if __name__ == "__main__":
    args = parse_args()
    if args.run_mode in ("calibration", "quick"):
        try:
            config = load_config()
            start_single_image_run(config, args.run_mode, args.positions)
        except Exception as e:
            print(f"An unexpected error occurred at the top level: {e}")
    else:
        try:
            config = load_config()
            csv_file = "C:/CodeLab/wellcounter/code/wellpositions_all_driftcompensated18.csv"
            batch = int(input("Enter the batch number: "))
            user_input = input("Please ensure that:\n"
                          "1) Plates are in their correct positions, and lids have been removed\n"
                          "2) Plates in columns 3-5 have been pushed to the left\n"
                          "3) White cardboard for alignment has been removed\n"
                          "4) All the lights in the room are turned off\n"
                          "(Press return to continue)\n")
            main(csv_file, batch, config)
        except Exception as e:
            print(f"An unexpected error occurred at the top level: {e}")
