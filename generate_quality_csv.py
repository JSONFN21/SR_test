
import os
import pandas as pd
import argparse
import sys
from tqdm import tqdm

try:
    import iris_iqm
except ImportError:
    print("Error: iris_iqm library not installed.")
    print("pip install iris-iqm")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Generate Quality Metrics CSV for a folder of images")
    parser.add_argument("--input", required=True, help="Input directory of images")
    parser.add_argument("--output", default="quality_metrics.csv", help="Output CSV file path")
    args = parser.parse_args()

    input_dir = args.input
    output_csv = args.output
    
    if not os.path.exists(input_dir):
        print(f"Error: Directory {input_dir} not found.")
        return

    data = []
    
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    files = []
    for root, dirs, filenames in os.walk(input_dir):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in valid_exts:
                files.append(os.path.join(root, f))
                
    print(f"Found {len(files)} images. Analyzing quality...")
    
    for file_path in tqdm(files):
        try:
            res = iris_iqm.evaluate(file_path)
            
            # get the file name and path
            row = {
                'filename': os.path.basename(file_path),
                'full_path': os.path.abspath(file_path),
                'error_code': res.error_code
            }
            
            if res.error_code == 0:
                # save all the quality scores if the analysis worked
                # we are using the iso metrics here
                row.update({
                    'iso_overall_quality': res.iso_overall_quality,
                    'iso_sharpness': res.iso_sharpness,
                    'iso_iris_pupil_concentricity': res.iso_iris_pupil_concentricity,
                    'iso_pupil_boundary_circularity': res.iso_pupil_boundary_circularity,
                    'iso_margin_adequacy': res.iso_margin_adequacy,
                    'iso_contrast': res.iso_contrast,
                    'iris_diameter': res.features.iris_diameter,
                    'pupil_diameter': res.features.pupil_diameter
                })
            else:
                 # if it failed we set the scores to zero or nan
                 row.update({
                    'iso_overall_quality': 0,
                    'iso_sharpness': 0,
                    'iris_diameter': 0
                 })
                 
            data.append(row)
            
        except Exception as e:
            print(f"Error analyzing {file_path}: {e}")
            
    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"Saved metrics to {output_csv}")

if __name__ == "__main__":
    main()
