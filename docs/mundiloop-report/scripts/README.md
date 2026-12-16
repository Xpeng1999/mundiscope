# Reproducing the preprint

Run these commands from the report directory in the original project tree. Use Python 3.11 or later with NumPy, Matplotlib 3.10, Pillow, PyYAML and PyMuPDF. The document build requires latexmk, pdfLaTeX, BibTeX, Latin Modern and Pandoc 3. The existing PDF figures suffice for a text-only revision.

1. Run `python3 scripts/verify.py` to compare the local inputs and deliverables with the recorded SHA-256 values.
2. To regenerate plots, run `python3 -B scripts/figures.py`. The numerical analysis reads only local files. The scripts use the relative locations in `scripts/inputs.json`.
3. Edit `latex/main.tex` and `latex/references.bib`. Run `python3 scripts/build.py` to compile and generate both companion views. The converter expects the existing one-paragraph-per-line convention, standard equation environments, single-line captions and simple booktabs tables.
4. Render the PDF with `pdftoppm -png -scale-to 1600` followed by the PDF filename and a temporary output prefix. Inspect every page and check any changes to the underlying evidence. After review, run `python3 scripts/verify.py --record` to refresh the manifest. PDF timestamps can change the file hash on recompilation.

The audit checks document structure, embedded raster counts, input assets, local links, selected numerical invariants, text hygiene and file hashes. Asset review also requires visual inspection.

The numerical replay keeps the planner disabled. The three resolver probes use a fixed archived audiovisual prior and controlled transcript, tag and level inputs. The pose photographs are contextual illustrations. The roll and pitch traces are normalized numerical trajectories. The original architecture PNG and SVG remain byte-identical to the approved files. Only the seven listed robot photographs are used in the repertoire figure.

The benchmark figures read the archived aggregate JSON files in benchmark_suite_v1/results. The input list also records the scoring code. No new model requests or device connections are needed. Review table values against these records before updating a manifest.
