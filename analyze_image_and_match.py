
import os
import sys
import argparse
import shutil
import subprocess
import cv2
import numpy as np

# configuration settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_SR_INPUT = os.path.join(BASE_DIR, 'temp_sr_input') 
TEMP_SR_OUTPUT = os.path.join(BASE_DIR, 'temp_sr_output') 
GIPET_BATCH_SCRIPT = os.path.join(BASE_DIR, 'run_gipet_batch.py')

# all images are normalized to this size before any test (metrics or hamming)
TARGET_SIZE = (256, 256)

# try to import the openiris library to calculate hamming distance
try:
    import iris
    from iris.nodes.matcher.hamming_distance_matcher import HammingDistanceMatcher
    IRIS_AVAILABLE = True
except ImportError:
    IRIS_AVAILABLE = False
    # silent fail in main logic if missing

# try to import the iris iqm library to calculate quality metrics
try:
    import iris_iqm
    IQM_AVAILABLE = True
except ImportError:
    IQM_AVAILABLE = False
    # silent fail in main logic if missing

def crop_for_iqm(img_path):
    # remove black borders and make sure image is big enough for analysis
    img = cv2.imread(img_path)
    if img is None: return img_path 
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours: return img_path
    
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    
    if w > img.shape[1] - 10 and h > img.shape[0] - 10:
        return img_path 
        
    pad = 5
    x = max(0, x - pad)
    y = max(0, y - pad)
    w = min(img.shape[1] - x, w + 2*pad)
    h = min(img.shape[0] - y, h + 2*pad)
    
    cropped = img[y:y+h, x:x+w]
    
    # make the image bigger so the software can see the iris better
    target_h = 512
    scale = target_h / cropped.shape[0]
    if scale > 1.0:
        cropped = cv2.resize(cropped, (0,0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
    # use splitext so .jpg files are never accidentally overwritten
    base, _ = os.path.splitext(img_path)
    new_path = base + "_processed.png"
    cv2.imwrite(new_path, cropped)
    return new_path

def resize_pad(img, target_size):
    # ensure original image matches SR output dimensions (padding if needed)
    h, w = img.shape[:2]
    target_h, target_w = target_size
    
    scale = min(target_w/w, target_h/h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    delta_w = target_w - new_w
    delta_h = target_h - new_h
    top, bottom = delta_h//2, delta_h-(delta_h//2)
    left, right = delta_w//2, delta_w-(delta_w//2)
    
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0,0,0])
    return padded

def get_metrics(path, label="Image"):
    if not IQM_AVAILABLE: return {}
    
    try:
        res = iris_iqm.evaluate(path)
        if res.error_code == 0:
            return {
                'Iris Diameter': res.features.iris_diameter, 
                'Concentricity': res.iso_iris_pupil_concentricity, 
                'Margin Adequacy': res.iso_margin_adequacy, 
                'Circularity': res.iso_pupil_boundary_circularity, 
                'Sharpness': res.iso_sharpness, 
                'Overall Quality': res.iso_overall_quality, 
            }
        else:
            return {}
    except Exception:
        return {}

def get_hamming_distance(img1_path, img2_path):
    if not IRIS_AVAILABLE: return None
    
    try:
        pipeline = iris.IRISPipeline()
        matcher = HammingDistanceMatcher(rotation_shift=15, normalise=True, norm_mean=0.45)
        
        img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
        
        if img1 is None or img2 is None: return None
        
        # force same dimensions before template extraction (fairness guarantee)
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        ir1 = iris.IRImage(img_data=img1, image_id="img1", eye_side="left")
        out1 = pipeline(ir1)
        tmpl1 = out1.get('iris_template') if isinstance(out1, dict) else getattr(out1, 'iris_template', None)
        
        ir2 = iris.IRImage(img_data=img2, image_id="img2", eye_side="left")
        out2 = pipeline(ir2)
        tmpl2 = out2.get('iris_template') if isinstance(out2, dict) else getattr(out2, 'iris_template', None)
        
        if tmpl1 is None or tmpl2 is None: return None
            
        score = matcher.run(tmpl1, tmpl2)
        return score
        
    except Exception:
        return None

def main():
    parser = argparse.ArgumentParser(description="Analyze Image SR")
    parser.add_argument("--image", required=True, help="Path to input low-res image")
    parser.add_argument("--reference", help="Path to high-res reference image (for matching)")
    args = parser.parse_args()
    
    img_path = args.image
    ref_path = args.reference
    
    if not os.path.exists(img_path):
        print(f"Error: Could not find image at {img_path}")
        return

    # cleanup temp folders to ensure fresh analysis
    for d in [TEMP_SR_INPUT, TEMP_SR_OUTPUT]:
        if os.path.exists(d): 
            try: shutil.rmtree(d)
            except: pass
        if not os.path.exists(d): os.makedirs(d)

    # 1. Run SR (GIPET) - We do this FIRST to get the target output size
    print("Enhancing image (this may take a moment)...")
    filename = os.path.basename(img_path)
    temp_in = os.path.join(TEMP_SR_INPUT, filename)
    
    if os.path.abspath(img_path) != os.path.abspath(temp_in):
        shutil.copy(img_path, temp_in)
    
    cmd = [sys.executable, GIPET_BATCH_SCRIPT, "--input", TEMP_SR_INPUT, "--output", TEMP_SR_OUTPUT]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        print("Error: Enhancement failed.")
        return
        
    # verify SR output
    base_name = os.path.splitext(filename)[0]
    candidates = [f for f in os.listdir(TEMP_SR_OUTPUT) if base_name in f and f.lower().endswith(('.png','.jpg'))]
    if not candidates:
        print("Error: Could not find the enhanced image.")
        return
    sr_path = os.path.join(TEMP_SR_OUTPUT, candidates[0])
    
    # load SR image to get dimensions
    sr_img = cv2.imread(sr_path)
    if sr_img is None:
        print("Error: Could not read enhanced image.")
        return
    sr_h, sr_w = sr_img.shape[:2]

    # 2. Normalize ALL images to TARGET_SIZE before any comparison
    # This guarantees original, SR output, and reference all start from the same resolution.
    print("Normalizing images to the same size...")
    orig_img = cv2.imread(img_path)
    if orig_img is None:
        print("Error reading original image.")
        return
    
    # normalize original
    padded_orig = resize_pad(orig_img, TARGET_SIZE)
    padded_orig_path = os.path.join(TEMP_SR_INPUT, f"{base_name}_resized.png")
    cv2.imwrite(padded_orig_path, padded_orig)
    
    # normalize SR output to same TARGET_SIZE
    sr_norm = resize_pad(sr_img, TARGET_SIZE)
    sr_norm_path = os.path.join(TEMP_SR_OUTPUT, f"{base_name}_sr_norm.png")
    cv2.imwrite(sr_norm_path, sr_norm)

    # 3. Analyze Metrics (all at same TARGET_SIZE going into crop_for_iqm)
    processed_orig_path = crop_for_iqm(padded_orig_path)
    print("Checking quality of original (scaled)...")
    metrics_orig = get_metrics(processed_orig_path, "Original")
    
    processed_sr_path = crop_for_iqm(sr_norm_path)
    print("Checking quality of enhanced image...")
    metrics_sr = get_metrics(processed_sr_path, "SR")
    
    # 4. Hamming Distance
    hd_orig = None
    hd_sr = None
    
    if ref_path:
        if os.path.exists(ref_path):
            if IRIS_AVAILABLE:
                print("Comparing against reference image...")
                # normalize reference to TARGET_SIZE — same as original and SR
                ref_img = cv2.imread(ref_path)
                if ref_img is not None:
                    ref_norm = resize_pad(ref_img, TARGET_SIZE)
                    ref_norm_path = os.path.join(TEMP_SR_INPUT, f"{base_name}_ref_norm.png")
                    cv2.imwrite(ref_norm_path, ref_norm)
                    proc_ref = crop_for_iqm(ref_norm_path)
                    
                    # compare scaled original vs ref
                    hd_orig = get_hamming_distance(processed_orig_path, proc_ref)
                    # compare SR vs ref
                    hd_sr = get_hamming_distance(processed_sr_path, proc_ref)
            else:
                print("Skipping matching (tool missing).")
        else:
            print(f"Warning: Reference image not found at {ref_path}")
            
    # 5. Report
    print("\n" + "="*40)
    print(f"REPORT: {filename}")
    print("="*40)
    
    print(f"{'Metric':<20} | {'Original':<8} | {'Enhanced':<8}")
    print("-" * 40)
    
    all_keys = set(metrics_orig.keys()) | set(metrics_sr.keys())
    priority = ['Overall Quality', 'Sharpness', 'Iris Diameter']
    sorted_keys = [k for k in priority if k in all_keys] + [k for k in all_keys if k not in priority]
    
    for k in sorted_keys:
        v_o = metrics_orig.get(k, 0)
        v_s = metrics_sr.get(k, 0)
        print(f"{k:<20} | {v_o:<8.2f} | {v_s:<8.2f}")
        
    if ref_path and IRIS_AVAILABLE:
        print("-" * 40)
        print("MATCHING SCORE (0.0 is perfect match)")
        
        orig_score = f"{hd_orig:.4f}" if hd_orig is not None else "Fail"
        sr_score = f"{hd_sr:.4f}" if hd_sr is not None else "Fail"
        
        print(f"Original: {orig_score}")
        print(f"Enhanced: {sr_score}")
        
        if hd_orig is not None and hd_sr is not None:
             if hd_sr < hd_orig:
                 print("Result: Improved Match")
             else:
                 print("Result: Worse Match")
             
    print("="*40)

if __name__ == "__main__":
    main()
