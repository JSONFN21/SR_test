
import os
import sys
import shutil
import subprocess
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import iris_iqm

try:
    import iris
    from iris.nodes.matcher.hamming_distance_matcher import HammingDistanceMatcher
    IRIS_AVAILABLE = True
except ImportError:
    IRIS_AVAILABLE = False
    print("Warning: open-iris not found. Hamming Distance will be skipped.")

# --- configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GIPET_BATCH_SCRIPT = os.path.join(BASE_DIR, 'run_gipet_batch.py')
TEMP_INPUT  = os.path.join(BASE_DIR, 'temp_batch_input')
TEMP_OUTPUT = os.path.join(BASE_DIR, 'temp_batch_output')
REFERENCE_DIR = r"c:/Users/JasonFred/OneDrive - clarkson.edu/Desktop/superresolution/data/reference_images_v4"

# all images are normalized to this size before any test
TARGET_SIZE = (256, 256)

# -------------------------------------------------------
# SHARED HELPERS
# -------------------------------------------------------

def resize_pad(img, target_size=TARGET_SIZE):
    """Resize + pad an image to target_size preserving aspect ratio."""
    h, w = img.shape[:2]
    target_h, target_w = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    dw = target_w - new_w
    dh = target_h - new_h
    top,  bottom = dh // 2, dh - dh // 2
    left, right  = dw // 2, dw - dw // 2
    return cv2.copyMakeBorder(resized, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=[0, 0, 0])

def save_normalized(img, out_path):
    """Resize/pad image and save to disk. Returns the saved path."""
    norm = resize_pad(img)
    cv2.imwrite(out_path, norm)
    return out_path

def get_metrics(path):
    """Return quality metrics dict or {} on failure."""
    try:
        res = iris_iqm.evaluate(path)
        if res.error_code == 0:
            return {
                'Overall Quality':  res.iso_overall_quality,
                'Sharpness':        res.iso_sharpness,
                'Iris Diameter':    res.features.iris_diameter,
                'Concentricity':    res.iso_iris_pupil_concentricity,
                'Circularity':      res.iso_pupil_boundary_circularity,
            }
    except Exception:
        pass
    return {}

def get_hamming(path1, path2):
    """Return Hamming Distance between two images (same dimensions required)."""
    if not IRIS_AVAILABLE:
        return None
    try:
        pipeline = iris.IRISPipeline()
        matcher  = HammingDistanceMatcher(rotation_shift=15, normalise=True, norm_mean=0.45)

        img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
        if img1 is None or img2 is None:
            return None

        # guarantee same dimensions
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_CUBIC)

        ir1  = iris.IRImage(img_data=img1, image_id="img1", eye_side="left")
        out1 = pipeline(ir1)
        t1   = out1.get('iris_template') if isinstance(out1, dict) else getattr(out1, 'iris_template', None)

        ir2  = iris.IRImage(img_data=img2, image_id="img2", eye_side="left")
        out2 = pipeline(ir2)
        t2   = out2.get('iris_template') if isinstance(out2, dict) else getattr(out2, 'iris_template', None)

        if t1 is None or t2 is None:
            return None
        return matcher.run(t1, t2)
    except Exception:
        return None

def find_reference(filename, ref_dir):
    """Try to find a matching high-quality reference image for a given filename.
       Matches by participant ID (first 6 chars) and eye side (Left/Right)."""
    try:
        base = os.path.splitext(filename)[0]  # e.g. 10616A_Left_Test_04
        parts = base.split('_')
        pid   = parts[0]  # e.g. 10616A
        side  = parts[1]  # e.g. Left
        for f in os.listdir(ref_dir):
            if pid in f and side in f:
                return os.path.join(ref_dir, f)
    except Exception:
        pass
    return None

# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

def main():
    import time
    # clean and prepare temp folders
    for d in [TEMP_INPUT, TEMP_OUTPUT]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)
            time.sleep(0.3)  # small wait for Windows to release folder handle
        os.makedirs(d, exist_ok=True)

    test_dir = r"c:/Users/JasonFred/OneDrive - clarkson.edu/Desktop/superresolution/data/test_dataset_v1"
    output_dir = os.path.join(BASE_DIR, 'metric_plots')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    valid_exts = {'.jpg', '.jpeg', '.png'}
    files = [f for f in os.listdir(test_dir)
             if os.path.splitext(f)[1].lower() in valid_exts]

    if not files:
        print("No images found.")
        return

    # ---- Step 1: Normalize ALL originals to TARGET_SIZE and copy to temp ----
    print(f"Normalizing {len(files)} images to {TARGET_SIZE}...")
    for f in files:
        img = cv2.imread(os.path.join(test_dir, f))
        if img is not None:
            save_normalized(img, os.path.join(TEMP_INPUT, f))

    # ---- Step 2: Run SR on normalized inputs ----
    print("Running Super-Resolution...")
    cmd = [sys.executable, GIPET_BATCH_SCRIPT,
           '--input', TEMP_INPUT, '--output', TEMP_OUTPUT]
    try:
        subprocess.run(cmd, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        print("SR failed.")
        return

    sr_files = os.listdir(TEMP_OUTPUT)

    # ---- Step 3: For each image, calculate metrics + Hamming Distance ----
    print("Calculating metrics and Hamming distances...")
    metric_rows = []
    hd_rows     = []

    for f in files:
        base = os.path.splitext(f)[0]

        # paths
        norm_orig_path = os.path.join(TEMP_INPUT, f)
        sr_candidates  = [s for s in sr_files if base in s]
        if not sr_candidates:
            continue
        sr_path = os.path.join(TEMP_OUTPUT, sr_candidates[0])

        # the SR output may differ slightly in size; normalize it too
        sr_img = cv2.imread(sr_path)
        if sr_img is None:
            continue
        sr_norm_path = sr_path.replace('.png', '_norm.png').replace('.jpg', '_norm.jpg')
        save_normalized(sr_img, sr_norm_path)

        # --- quality metrics (both images now same TARGET_SIZE) ---
        m_orig = get_metrics(norm_orig_path)
        m_sr   = get_metrics(sr_norm_path)

        for k, v in m_orig.items():
            metric_rows.append({'Metric': k, 'Value': v, 'Type': 'Original'})
        for k, v in m_sr.items():
            metric_rows.append({'Metric': k, 'Value': v, 'Type': 'Enhanced'})

        # --- Hamming Distance (needs a reference image) ---
        if IRIS_AVAILABLE:
            ref_path = find_reference(f, REFERENCE_DIR)
            if ref_path:
                # normalize reference to same size
                ref_img = cv2.imread(ref_path)
                if ref_img is not None:
                    ref_norm_path = os.path.join(TEMP_INPUT, f"ref_{f}")
                    save_normalized(ref_img, ref_norm_path)

                    hd_orig = get_hamming(norm_orig_path, ref_norm_path)
                    hd_sr   = get_hamming(sr_norm_path,   ref_norm_path)

                    if hd_orig is not None:
                        hd_rows.append({'Value': hd_orig, 'Type': 'Original'})
                    if hd_sr is not None:
                        hd_rows.append({'Value': hd_sr,   'Type': 'Enhanced'})

    if not metric_rows:
        print("No metrics available to plot.")
        return

    df_metrics = pd.DataFrame(metric_rows)
    sns.set_style("whitegrid")
    palette = {"Original": "#5B9BD5", "Enhanced": "#ED7D31"}

    # ---- Plot 1: All quality metrics in one figure (2x3 grid) ----
    metrics_list = df_metrics['Metric'].unique()
    n = len(metrics_list)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows))
    axes = axes.flatten()

    for i, metric in enumerate(metrics_list):
        subset = df_metrics[df_metrics['Metric'] == metric]
        sns.boxplot(x='Type', y='Value', hue='Type', data=subset,
                    palette=palette, ax=axes[i], width=0.5, legend=False)
        axes[i].set_title(metric, fontsize=13, fontweight='bold')
        axes[i].set_xlabel('')
        axes[i].set_ylabel(metric)

    # hide unused subplot panels
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Quality Metrics: Original vs Enhanced (SR)',
                 fontsize=16, fontweight='bold', y=1.01)
    fig.tight_layout()
    metrics_path = os.path.join(output_dir, 'quality_metrics_combined.png')
    fig.savefig(metrics_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved: {metrics_path}")

    # ---- Plot 2: Hamming Distance (separate figure) ----
    if hd_rows:
        df_hd = pd.DataFrame(hd_rows)
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.boxplot(x='Type', y='Value', hue='Type', data=df_hd,
                    palette=palette, ax=ax2, width=0.4, legend=False)
        ax2.axhline(0.32, color='red', linestyle='--', linewidth=1.5,
                    label='Match Threshold (0.32)')
        ax2.set_title('Hamming Distance vs Reference\n(Lower is Better)',
                      fontsize=14, fontweight='bold')
        ax2.set_ylabel('Hamming Distance')
        ax2.set_xlabel('')
        ax2.legend()
        fig2.tight_layout()
        hd_path = os.path.join(output_dir, 'hamming_distance.png')
        fig2.savefig(hd_path, bbox_inches='tight', dpi=150)
        plt.close(fig2)
        print(f"Saved: {hd_path}")
    else:
        print("No Hamming Distance data to plot (check reference images or open-iris install).")

    print("All done.")

if __name__ == "__main__":
    main()
