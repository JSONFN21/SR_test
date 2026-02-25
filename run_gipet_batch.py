
import sys
import shutil
import os
from pathlib import Path
import cv2
import yaml
import argparse

# --- configuration start ---

# please change this path to where you installed the gipet library
# the gipet library is required for this script to work
# example: r"c:\users\yourname\documents\gipet"
GIPET_ROOT = Path(r"c:\Users\JasonFred\OneDrive - clarkson.edu\Desktop\superresolution\libs\GIPET") # <<< change this >>>

# add the ninja build tool to the system path if needed
# example: r"c:\users\yourname\appdata\roaming\python\python39\scripts"
ninja_path = r"" # <<< change this if needed >>>
if ninja_path:
    os.environ["PATH"] += os.pathsep + ninja_path

# --- configuration end ---

sys.path.append(str(GIPET_ROOT))

# try to import the gipet modules and show a helpful error if it fails
try:
    import src.archs
    import src.data
    import src.models
    from basicsr.test import test_pipeline
except ImportError as e:
    print(f"Error importing GIPET modules: {e}")
    print(f"Please ensure GIPET_ROOT is pointing to the correct GIPET installation directory: {GIPET_ROOT}")
    print("Also ensure that dependencies like 'basicsr' are installed in your Python environment.")
    sys.exit(1)

def resize_inputs(input_dir, output_dir, size=(256, 256)):
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    
    count = 0
    import numpy as np
    
    for img_path in input_dir.glob("*"):
        if img_path.suffix.lower() in ['.jpg', '.png', '.jpeg', '.bmp']:
            img = cv2.imread(str(img_path))
            if img is not None:
                # resize the image while keeping its shape correct
                h, w = img.shape[:2]
                target_h, target_w = size
                
                scale = min(target_w/w, target_h/h)
                new_w = int(w * scale)
                new_h = int(h * scale)
                
                resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                
                # fill the empty space with black pixels to fit the box
                delta_w = target_w - new_w
                delta_h = target_h - new_h
                top, bottom = delta_h//2, delta_h-(delta_h//2)
                left, right = delta_w//2, delta_w-(delta_w//2)
                
                padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0,0,0])
                
                cv2.imwrite(str(output_dir / img_path.name), padded)
                count += 1
    print(f"Resized {count} images to {output_dir}")

def update_config(config_path, input_dir):
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)
    
    # set the input folders in the config file
    data['datasets']['test_1']['dataroot_lq'] = str(input_dir)
    data['datasets']['test_1']['dataroot_gt'] = str(input_dir)

    # automatically fix the model paths to be relative to the gipet root
    # this makes the setup foolproof for other users
    decoder_path = GIPET_ROOT / "expereiments" / "pretrained_models" / "990000_v2.pt"
    pretrain_g_path = GIPET_ROOT / "expereiments" / "train_Gformer" / "models" / "net_g_91336.pth"
    
    if not decoder_path.exists():
        print(f"Warning: Decoder model not found at {decoder_path}")
        print("Please check your GIPET installation and ensure model weights are downloaded.")
        
    if not pretrain_g_path.exists():
        print(f"Warning: Pretrained model not found at {pretrain_g_path}")
        print("Please check your GIPET installation and ensure model weights are downloaded.")

    data['network_g']['decoder_load_path'] = str(decoder_path)
    data['path']['pretrain_network_g'] = str(pretrain_g_path)
    
    # ensure output paths are correct so we can find them later
    data['path']['results_root'] = str(GIPET_ROOT / "results" / "test_gformer_iris")
    data['path']['log'] = str(GIPET_ROOT / "results" / "test_gformer_iris")
    data['path']['visualization'] = str(GIPET_ROOT / "results" / "test_gformer_iris" / "visualization")
    
    with open(config_path, 'w') as f:
        yaml.dump(data, f)

def post_process_results(results_dir, output_dir):
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        
    count = 0
    # gipet creates a specific output folder structure
    # we copy just the images we need to our output folder
    for res_path in results_dir.glob("*"):
        if res_path.is_file() and res_path.suffix.lower() in ['.png', '.jpg']:
             shutil.copy(str(res_path), str(output_dir / res_path.name))
             count += 1
    print(f"Copied {count} results to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Run G-IPET Inference Batch")
    parser.add_argument("--input", required=True, help="Input directory of images")
    parser.add_argument("--output", required=True, help="Output directory for SR images")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} does not exist")
        sys.exit(1)

    # create a temporary folder for processed inputs to avoid mess
    resized_dir = GIPET_ROOT / "temp_inputs_resized_tool"
    if resized_dir.exists(): 
        try:
            shutil.rmtree(resized_dir)
        except:
             pass
    if not resized_dir.exists():
        resized_dir.mkdir(parents=True)
    resize_inputs(input_dir, resized_dir, size=(256, 256))

    # update the configuration file with the new input path
    # assuming the standard location for the config file
    config_path = GIPET_ROOT / "options" / "test_gformer_iris.yml"
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        print("Please check your GIPET installation structure.")
        sys.exit(1)

    print(f"Updating config {config_path}...")
    update_config(config_path, resized_dir)

    # run the actual inference process
    # we trick the system into thinking we ran it from the command line
    sys.argv = [sys.argv[0], "-opt", str(config_path)]
    print("Starting G-IPET Inference...")
    try:
        test_pipeline(GIPET_ROOT)
    except Exception as e:
        print(f"Inference failed: {e}")
        sys.exit(1)
        
    # collect the result images and move them
    # usually basicsr puts results in the current folder
    results_base = Path("results/test_gformer_iris/visualization/validation")
    if not results_base.exists():
        # check if it is inside the gipet root folder instead
        results_base = GIPET_ROOT / "results/test_gformer_iris/visualization/validation"
        
    if results_base.exists():
        print(f"Found results at {results_base}")
        post_process_results(results_base, output_dir)
    else:
        # we could not find the output folder
        print(f"Error: Could not find results directory at {results_base}!")
        print("Please check where BasicSR is outputting results.")
        sys.exit(1)

    print("Batch Inference Complete.")

if __name__ == "__main__":
    main()
