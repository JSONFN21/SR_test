
import os
import sys
import argparse
import shutil
import subprocess
import pandas as pd
import cv2
import numpy as np
import time

# configuration settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_SR_INPUT = os.path.join(BASE_DIR, 'temp_sr_input') 
TEMP_SR_OUTPUT = os.path.join(BASE_DIR, 'temp_sr_output') 
GIPET_BATCH_SCRIPT = os.path.join(BASE_DIR, 'run_gipet_batch.py')

# try to import the openiris library to calculate hamming distance
try:
    import iris
    from iris.nodes.matcher.hamming_distance_matcher import HammingDistanceMatcher
    IRIS_AVAILABLE = True
except ImportError:
    IRIS_AVAILABLE = False
    print("Warning: open-iris library not found. Hamming Distance calculation will be skipped.")

# try to import the iris iqm library to calculate quality metrics
try:
    import iris_iqm
    IQM_AVAILABLE = True
except ImportError:
    IQM_AVAILABLE = False
    print("Warning: iris_iqm library not found. Quality metrics will be skipped.")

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
        
    new_path = img_path.replace(".png", "_processed.png")
    cv2.imwrite(new_path, cropped)
    return new_path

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
            # silent fail on error code
            return {}
    except Exception as e:
        # silent fail on exception to keep output clean
        return {}

def get_hamming_distance(img1_path, img2_path):
    if not IRIS_AVAILABLE: return None
    
    # set up the matching process with standard settings
    # we use default settings to keep things simple
    try:
        pipeline = iris.IRISPipeline()
        matcher = HammingDistanceMatcher(rotation_shift=15, normalise=True, norm_mean=0.45)
        
        # load images as grayscale to make them easier to process
        # using opencv to read the image file
        img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
        
        if img1 is None or img2 is None: return None
        
        # process the first image to get its unique iris code
        ir1 = iris.IRImage(img_data=img1, image_id="img1", eye_side="left") # Side arbitrary for matching
        out1 = pipeline(ir1)
        tmpl1 = out1.get('iris_template') if isinstance(out1, dict) else getattr(out1, 'iris_template', None)
        
        # process the second image to get its unique iris code
        ir2 = iris.IRImage(img_data=img2, image_id="img2", eye_side="left")
        out2 = pipeline(ir2)
        tmpl2 = out2.get('iris_template') if isinstance(out2, dict) else getattr(out2, 'iris_template', None)
        
        if tmpl1 is None or tmpl2 is None: 
            return None
            
        # compare the two iris codes to see how similar they are
        score = matcher.run(tmpl1, tmpl2)
        return score
        
    except Exception:
        # silent fail
        return None

def main():
    parser = argparse.ArgumentParser(description="Analyze Image SR and (Optional) Matching")
    parser.add_argument("--image", required=True, help="Path to input low-res image")
    parser.add_argument("--reference", help="Path to high-res reference image (for matching)")
    args = parser.parse_args()
    
    img_path = args.image
    ref_path = args.reference
    
    if not os.path.exists(img_path):
        print(f"Error: Could not find image at {img_path}")
        return

    # make sure the temporary folders exist
    for d in [TEMP_SR_INPUT, TEMP_SR_OUTPUT]:
        if not os.path.exists(d): os.makedirs(d)

    # 1. Metrics - Original
    print(f"Checking quality of original image...")
    metrics_orig = get_metrics(img_path, "Original")

    # 2. Run SR (GIPET)
    print("Enhancing image (this may take a moment)...")
    filename = os.path.basename(img_path)
    temp_in = os.path.join(TEMP_SR_INPUT, filename)
    
    # only copy if the source and destination are different
    if os.path.abspath(img_path) != os.path.abspath(temp_in):
        shutil.copy(img_path, temp_in)
    
    cmd = [sys.executable, GIPET_BATCH_SCRIPT, "--input", TEMP_SR_INPUT, "--output", TEMP_SR_OUTPUT]
    try:
        # run quietly unless there is an error
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        print("Error: Enhancement failed.")
        return
        
    # find the result image
    base_name = os.path.splitext(filename)[0]
    candidates = [f for f in os.listdir(TEMP_SR_OUTPUT) if base_name in f and f.lower().endswith(('.png','.jpg'))]
    if not candidates:
        print("Error: Could not find the enhanced image.")
        return
    sr_path = os.path.join(TEMP_SR_OUTPUT, candidates[0])
    
    # prepare the super-resolution image for analysis
    processed_sr_path = crop_for_iqm(sr_path)
    print(f"Checking quality of enhanced image...")
    metrics_sr = get_metrics(processed_sr_path, "SR")
    
    # 3. Hamming Distance (if Ref provided)
    hd_orig = None
    hd_sr = None
    
    if ref_path:
        if os.path.exists(ref_path):
            if IRIS_AVAILABLE:
                print("Comparing against reference image...")
                # prepare the reference image so it matches the input format
                proc_ref = crop_for_iqm(ref_path)
                
                hd_orig = get_hamming_distance(img_path, proc_ref)
                hd_sr = get_hamming_distance(processed_sr_path, proc_ref)
            else:
                print("Skipping matching (tool missing).")
        else:
             print(f"Warning: Reference image not found at {ref_path}")
            
    # 4. Report
    print("\n" + "="*40)
    print(f"REPORT: {filename}")
    print("="*40)
    
    # display the quality metrics in a table
    print(f"{'Metric':<20} | {'Original':<8} | {'Enhanced':<8}")
    print("-" * 40)
    
    all_keys = set(metrics_orig.keys()) | set(metrics_sr.keys())
    # sort the metrics to show the most important ones first
    priority = ['Overall Quality', 'Sharpness', 'Iris Diameter']
    sorted_keys = [k for k in priority if k in all_keys] + [k for k in all_keys if k not in priority]
    
    for k in sorted_keys:
        v_o = metrics_orig.get(k, 0)
        v_s = metrics_sr.get(k, 0)
        print(f"{k:<20} | {v_o:<8.2f} | {v_s:<8.2f}")
        
    # show the hamming distance scores if we have them
    if ref_path and IRIS_AVAILABLE:
        print("-" * 40)
        print("MATCHING SCORE (Lower is Better)")
        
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
