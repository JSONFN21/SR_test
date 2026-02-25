
import os
import cv2
import numpy as np
from scipy import stats
from generate_batch_plots import get_hamming, resize_pad, TARGET_SIZE, find_reference, REFERENCE_DIR

TEMP_INPUT  = 'temp_batch_input'
TEMP_OUTPUT = 'temp_batch_output'
test_dir = r'c:/Users/JasonFred/OneDrive - clarkson.edu/Desktop/superresolution/data/test_dataset_v1'
valid_exts = {'.jpg', '.jpeg', '.png'}
files = [f for f in os.listdir(test_dir) if os.path.splitext(f)[1].lower() in valid_exts]
sr_files = os.listdir(TEMP_OUTPUT)

paired_orig = []
paired_sr   = []

for f in files:
    base = os.path.splitext(f)[0]
    norm_orig = os.path.join(TEMP_INPUT, f)
    sr_cands  = [s for s in sr_files if base in s and 'norm' in s]
    if not sr_cands:
        continue
    sr_norm = os.path.join(TEMP_OUTPUT, sr_cands[0])
    ref_path = find_reference(f, REFERENCE_DIR)
    if not ref_path:
        continue
    ref_img = cv2.imread(ref_path)
    if ref_img is None:
        continue
    ref_norm_path = os.path.join(TEMP_INPUT, f'ref_{f}')
    cv2.imwrite(ref_norm_path, resize_pad(ref_img, TARGET_SIZE))

    ho = get_hamming(norm_orig, ref_norm_path)
    hs = get_hamming(sr_norm,   ref_norm_path)

    # only keep pairs where BOTH succeeded
    if ho is not None and hs is not None:
        paired_orig.append(ho)
        paired_sr.append(hs)

print(f'Valid pairs: {len(paired_orig)}')
print()
print(f'Original  mean={np.mean(paired_orig):.4f}  std={np.std(paired_orig):.4f}  min={np.min(paired_orig):.4f}  max={np.max(paired_orig):.4f}')
print(f'Enhanced  mean={np.mean(paired_sr):.4f}  std={np.std(paired_sr):.4f}  min={np.min(paired_sr):.4f}  max={np.max(paired_sr):.4f}')
t, p = stats.ttest_rel(paired_orig, paired_sr)
print()
print(f'Paired t-test: t={t:.4f}  p={p:.6f}')
print(f'Significant (p<0.05): {"YES" if p < 0.05 else "NO"}')
orig_match = sum(1 for s in paired_orig if s < 0.32)
sr_match   = sum(1 for s in paired_sr   if s < 0.32)
print()
print(f'Below match threshold (<0.32): Original={orig_match}/{len(paired_orig)}, Enhanced={sr_match}/{len(paired_sr)}')
print()
diff = np.array(paired_sr) - np.array(paired_orig)
direction = "WORSE (HD increased)" if np.mean(diff) > 0 else "BETTER (HD decreased)"
print(f'Mean change after SR: {np.mean(diff):+.4f} -> {direction}')
