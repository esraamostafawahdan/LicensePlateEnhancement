# Grayscale License Plate Image Enhancement
Classical image processing on paired LPBlur images. No ML training. The original archive is read directly and never modified.

## Windows CMD (Python 3.11 recommended)
Download LPBlur from https://github.com/haoyGONG/LPDGAN or use the supplied archive. Place LPBlur.zip inside dataset/ (archive contains LPBlur/blur and LPBlur/sharp).

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py --dataset dataset/LPBlur.zip
```
Use `--output outputs_new` to keep previous runs. A smoke run: `python main.py --count 12 --validation 4 --output smoke`.

Outputs: grayscale and enhanced PNGs, comparisons and histograms, charts, results CSVs (split, validation, per-image, summary, brightness), JSON audit and parameters. The default uses 100 validation and 500 held-out pairs, seed 42. The archive is not bundled; use your original copy. No OCR is implemented because no text labels were found in the archive. Brightness quartile is a proxy, not verified lighting metadata. Local Wiener is denoising, not PSF-based deconvolution.

Troubleshooting: missing archive: check path; missing module: activate environment and install requirements; mismatched shapes or corrupt files: logged/skipped; insufficient valid pairs: check archive. Windows execution instructions are provided but the actual run was on Linux.
