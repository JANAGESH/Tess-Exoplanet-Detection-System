**🌟 Exoplanet Transit Detection Using TESS Light Curves**

**📌 Overview:**
This repository contains the core implementation of an Exoplanet Transit Detection Pipeline using real TESS light curve FITS files.
The script performs:

1. Light curve preprocessing

2. Transit injection

3. BLS period search

4. Fast-fold matrix generation

5. Dataset creation and visualization

Everything is handled inside main.py, with dependencies listed in requirements.txt.

**📁 Repository Contents** <br/>
main.py             # Full detection and dataset generation pipeline <br/>
requirements.txt    # Python package dependencies

**📂 About the tess_fits/ Folder** <br/>
**✔ What is tess_fits/?**

tess_fits/ is the input folder where you place your TESS light curve FITS files.

**✔ Why does it exist?** <br/>

The script expects this folder to exist because main.py reads files from it using:

**FITS_DIR = "tess_fits"** <br/>

This means the script automatically looks inside:

tess_fits/

for .fits files to process.

**✔ How was it created?**

You (the user) create this folder manually in your project directory.
It is not generated automatically by the script — the script only reads from it.

**✔ What should you put inside it?**

Download TESS light curve files (usually named like this):

tess2020...-s_lc.fits <br/>
tess2021...-lc.fits


Place all these .fits files into:

tess_fits/

**✔ Folder structure before running the pipeline:** <br/>
RnD Project/ <br/>
│ <br/>
├── main.py <br/>
├── requirements.txt <br/>
├── tess_fits/               # <-- YOU CREATE THIS <br/>
│      ├── file1.fits <br/>
│      ├── file2.fits <br/>
│      └── ... <br/>


If this folder does not exist, main.py cannot start processing.

**🚀 How to Run**

Make sure your project folder looks like this:

tess_fits/        ← put all your .fits files here
main.py
requirements.txt


Then run:

**python main.py**


The script will: <br/>

✔ Read each .fits file inside tess_fits/ <br/>
✔ Process it <br/>
✔ Inject optional transit <br/>
✔ Run BLS <br/>
✔ Produce heatmaps and matrices <br/>
✔ Save results into the outputs/ folder <br/>

**📊 Output Structure**

After running the pipeline, an outputs/ folder will appear: <br/>

outputs/ <br/>
    arrays/          # .npy and .npz files <br/>
    images/ <br/>
        fastfold/    # Heatmap images <br/>
dataset_summary.csv  # Main metadata summary file <br/>

**🛠️ Installation** <br/>
1. Create Virtual Environment (Optional) <br/>
python -m venv .venv <br/>
source .venv/Scripts/activate  # Windows <br/>
source .venv/bin/activate   # Mac/Linux <br/>

2. Install dependencies <br/>
pip install -r requirements.txt <br/>

**📦 Dependencies** <br/>
numpy <br/>
scipy <br/>
pandas <br/>
matplotlib <br/>
tqdm <br/>
astropy <br/>
lightkurve <br/>
batman-package <br/>
ipython <br/>

**👨‍💻 Author** <br/>

**Name:** Janagesh R <br/>
**Project:** R&D Project – Exoplanet Transit Detection Using AI/ML <br/>
