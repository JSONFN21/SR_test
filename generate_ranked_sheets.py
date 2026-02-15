
import pandas as pd
import cv2
import os
import sys
import numpy as np
import argparse

# configuration settings
# these can be changed when running the script
CSV_FILE = "quality_metrics.csv"
OUTPUT_DIR = "candidate_sheets"

def parse_metadata_from_path(path):
    # tries to find the participant id and eye side from folder name
    # looks for format like pid_side inside the path
    try:
        # assumes a standard folder structure
        folder = os.path.basename(os.path.dirname(path))
        parts = folder.split('_')
        if len(parts) >= 2:
            pid = parts[0]
            side_code = parts[1] 
            side = 'Left' if 'L' in side_code else 'Right'
            return pid, side
    except:
        pass
    
    # if that fails we return unknown
    return "Unknown", "Unknown"

def main():
    parser = argparse.ArgumentParser(description="Generate Visual Comparison Sheets (Ranked Grids)")
    parser.add_argument("--csv", default=CSV_FILE, help="Path to quality metrics CSV")
    parser.add_argument("--output", default=OUTPUT_DIR, help="Output directory for sheets")
    args = parser.parse_args()
    
    csv_path = args.csv
    out_dir = args.output
    
    if not os.path.exists(csv_path):
        print(f"Error: CSV file {csv_path} not found.")
        print("Run generate_quality_csv.py first.")
        return
        
    print("Loading data...")
    df = pd.read_csv(csv_path)
    
    # checking if we have the id information
    # if not we try to guess it from the file path
    if 'participant_id' not in df.columns or 'eye_side' not in df.columns:
        print("Inferring metadata from paths...")
        meta = df['full_path'].apply(lambda x: pd.Series(parse_metadata_from_path(x)))
        df['participant_id'] = meta[0]
        df['eye_side'] = meta[1]
    
    df = df.dropna(subset=['participant_id', 'eye_side'])
    
    # verify we have all the metric columns we need
    # if ones are missing we fill with zero
    cols = ['iso_overall_quality', 'iris_diameter', 'iso_iris_pupil_concentricity', 'iso_pupil_boundary_circularity']
    for c in cols:
        if c not in df.columns:
            print(f"Warning: Column {c} missing. Filling with 0.")
            df[c] = 0
        else:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
            
    # calculate a score based on quality and circularity
    # small irises get a big penalty so they are ranked lower
    def calculate_score(row):
        base = 0.4 * row['iso_overall_quality'] + 0.4 * row['iso_iris_pupil_concentricity'] + 0.2 * row['iso_pupil_boundary_circularity']
        if row['iris_diameter'] < 250:
            return base - 1000 # heavily penalize small irises
        return base

    df['selection_score'] = df.apply(calculate_score, axis=1)

    # create the output folder if needed
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    eyes = df.groupby(['participant_id', 'eye_side'])
    
    # store the top 10 rankings for each eye
    ranked_candidates = {} 
    
    unique_eyes = sorted(list(eyes.groups.keys())) 
    print(f"Found {len(unique_eyes)} unique eyes/groups.")
    
    for (pid, side), group in eyes:
        top_n = group.sort_values('selection_score', ascending=False).head(10)
        top_n = top_n.reset_index(drop=True)
        ranked_candidates[(pid, side)] = top_n

    # create 10 sheets one for each rank position
    for rank in range(10):
        print(f"Creating Sheet {rank+1}...")
        
        images = []
        
        for (pid, side) in unique_eyes:
            candidates = ranked_candidates[(pid, side)]
            
            img_data = None
            label_text = f"{pid} {side} (Rank {rank+1})"
            sub_text = "N/A"
            color = (128, 128, 128)
            
            if rank < len(candidates):
                row = candidates.iloc[rank]
                path = row['full_path']
                
                qual = row['iso_overall_quality']
                diam = row['iris_diameter']
                conc = row['iso_iris_pupil_concentricity']
                
                sub_text = f"Q:{qual:.0f} D:{diam:.0f} C:{conc:.1f}"
                
                if os.path.exists(path):
                    img = cv2.imread(path)
                    if img is not None:
                         # make the image small for the grid
                         img = cv2.resize(img, (250, 200)) 
                         img_data = img
                         
                         # color code the text based on quality
                         if diam >= 250 and conc > 85: color = (0, 255, 0) # green means good
                         elif diam >= 250: color = (0, 255, 255) # yellow means ok size
                         else: color = (0, 0, 255) # red means too small
            
            if img_data is None:
                img_data = np.zeros((200, 250, 3), dtype=np.uint8)
                
            # add text labels to the image
            cv2.putText(img_data, label_text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(img_data, sub_text, (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # put the filename at the bottom
            if rank < len(candidates):
                 fname = os.path.basename(path)
                 cv2.putText(img_data, fname, (5, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,200,200), 1)

            images.append(img_data)

        # arrange all images into a grid
        # figure out how many rows and columns we need
        n_imgs = len(images)
        cols = int(np.ceil(np.sqrt(n_imgs)))
        rows = int(np.ceil(n_imgs / cols))
        
        # add blank black squares if we need to fill space
        blank = np.zeros((200, 250, 3), dtype=np.uint8)
        while len(images) < rows * cols:
            images.append(blank)
            
        # combine the images row by row
        grid_rows = []
        for r in range(rows):
            row_imgs = images[r*cols : (r+1)*cols]
            grid_row = np.hstack(row_imgs)
            grid_rows.append(grid_row)
            
        final_grid = np.vstack(grid_rows)
            
        out_name = f"candidates_rank_{rank+1:02d}.png"
        cv2.imwrite(os.path.join(out_dir, out_name), final_grid)

    print(f"Done. Saved sheets to {out_dir}")

if __name__ == "__main__":
    main()
