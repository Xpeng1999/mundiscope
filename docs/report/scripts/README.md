# Reproducing the preprint

Run these commands from the report directory in the original project tree. Use Python 3.11 or later with NumPy, Matplotlib 3.10, Pillow, PyYAML and PyMuPDF. The document build requires latexmk, pdfLaTeX, BibTeX, Latin Modern and Pandoc 3. The existing PDF figures suffice for a text-only revision.

1. Run `python3 scripts/verify.py` to compare the local inputs and deliverables with the recorded SHA-256 values.
2. To regenerate plots, run `python3 -B scripts/figures.py`. The numerical analysis reads only local files. The scripts use the relative locations in `scripts/inputs.json`.
3. Edit `latex/main.tex` and `latex/references.bib`. Run `python3 scripts/build.py` to compile and generate both companion views. The converter expects the existing one-paragraph-per-line convention, standard equation environments, single-line captions and simple booktabs tables.
4. Render the PDF with `pdftoppm -png -scale-to 1600` followed by the PDF filename and a temporary output prefix. Inspect every page and check any changes to the underlying evidence. After review, run `python3 scripts/verify.py --record` to refresh the manifest. PDF timestamps can change the file hash on recompilation.

The audit checks document structure, embedded raster counts, input assets, local links, selected numerical invariants, text hygiene and file hashes. Asset review also requires visual inspection.

The calibration, isolated-clip and stream evaluations use separate protocols. Figure 3 shows the development risk curve separately from the two ET-test operating points. Figure 5 distinguishes queue lag from time to the last overlapping result. The evidence directory contains archived records with local machine paths removed. The original copies remain in the dated backup.

The benchmark figures read the archived aggregate JSON files in benchmark_suite_v1/results. The input list also records the scoring code. No new model requests or device connections are needed. Review table values against these records before updating a manifest.
