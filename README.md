# SR Comparison Toolbox

This toolbox contains a set of scripts to evaluate and visualize the quality of Super-Resolution (SR) applied to iris images. It supports calculating quality metrics (ISO/IQM), matching performance (Hamming Distance), and generating visual comparison sheets.

## Prerequisites

1.  **Python 3.9+**
2.  **Dependencies**:
    *   `opencv-python`
    *   `numpy`
    *   `pandas`
    *   `tqdm`
    *   `matplotlib` (for plots if needed)
    
    **Special Libraries:**
    *   **GIPET** (or your SR model code): You must clone this repository.
    *   **iris-iqm**: For quality metrics (`pip install iris-iqm`).
    *   **open-iris** (Optional): For Hamming Distance matching. If not installed, HD calculation is skipped. (`pip install open-iris-sdk` or follow instructions).

## Setup

1.  **Install Required Libraries**:
    ```bash
    pip install opencv-python numpy pandas tqdm iris-iqm
    ```
2.  **Configure GIPET Path**:
    Open `run_gipet_batch.py` and modify the `GIPET_ROOT` variable to point to your GIPET installation folder.
    ```python
    GIPET_ROOT = Path(r"C:/Path/To/Your/GIPET") 
    ```
    *Note: The script will automatically locate the model weights and configure the output paths relative to this folder. You do not need to edit any YAML configuration files manually.*

## Scripts Overview

### 1. `generate_quality_csv.py`
**Purpose**: Scans a directory of images, calculates quality metrics for each, and saves them to a CSV file.
**Usage**:
```bash
python generate_quality_csv.py --input "path/to/my/images" --output "my_quality_metrics.csv"
```
**Output**: A CSV file containing file paths, ISO quality scores, sharpness, diameter, etc.

### 2. `generate_ranked_sheets.py`
**Purpose**: Uses the quality metrics CSV to generate visual ranking sheets (grids of images) sorted by quality.
**Usage**:
```bash
python generate_ranked_sheets.py --csv "my_quality_metrics.csv" --output "candidate_sheets"
```
**Output**: A set of `.png` images in the `candidate_sheets` folder, showing top-ranked images per eye.

### 3. `analyze_image_and_match.py`
**Purpose**: Run the full pipeline on a single image:
    1.  Calculate Original Metrics.
    2.  Run Super-Resolution (SR).
    3.  Calculate SR Metrics.
    4.  (Optional) Calculate Hamming Distance against a Reference Image (requires `open-iris`).
**Usage**:
```bash
# Basic (Metrics Only)
python analyze_image_and_match.py --image "samples/low_res_eye.jpg"

# With Reference Matching (Calculates Hamming Distance)
python analyze_image_and_match.py --image "samples/low_res_eye.jpg" --reference "samples/high_res_ref.jpg"
```
**Output**: Prints a detailed report to the console and saves the SR output in `temp_sr_output`.

### 4. `run_gipet_batch.py`
**Purpose**: Helper script used by the other tools to run the GIPET SR inference. You can also use it directly to process a whole folder.
**Usage**:
```bash
python run_gipet_batch.py --input "low_res_folder" --output "sr_output_folder"
```

## Typical Workflow

1.  **Batch Analysis**: Run `generate_quality_csv.py` on your dataset to get baseline metrics.
2.  **Visualization**: Run `generate_ranked_sheets.py` so you can visually inspect the best/worst images.
3.  **Deep Dive**: Pick a specific image and a reference, and run `analyze_image_and_match.py` to see exactly how SR improves (or degrades) the quality and matching score.
