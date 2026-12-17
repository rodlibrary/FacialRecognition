# CrossCountry AI: athlete face recognition (Cross Country 2003)

Recognizes athletes in Cross Country 2003 photos using InsightFace (ArcFace) face embeddings.
No model training is involved: each athlete is known through one or more reference photos (the *gallery*),
and every face found in a photo is matched against it. Everything runs locally; no photo leaves the computer.

> **Private data.** This repository contains athletes' names, photos and facial data (biometric data).
> Keep the repository **private** and share it only with people who are allowed to have this data.

## Getting started (team members)
1. On this GitHub page, click **Code → Download ZIP** and unzip it (e.g. into *Documents*).
2. Follow [HOW_TO_USE.md](HOW_TO_USE.md): double-click **`Start Athlete App`** (`Start Athlete App.pyw`).
   The first start installs everything automatically (about 10 minutes, needs internet).

Requirements: Windows 10/11 (64-bit), Python (any version from python.org; the launcher installs 3.11 if
needed), and internet access to **pypi.org** and **github.com** for the first start only.

Each download is an independent copy: athletes added or photos processed on one computer do not appear on
other computers until the maintainer uploads them here.

## Updating the repository (maintainer)
Use **GitHub Desktop** (desktop.github.com), not drag-and-drop on the website (the website accepts at most
100 files at a time, and the project has several hundred).
1. *File → Clone repository*, choose this repository and a local folder (first time only).
2. Copy your changed files into that folder. `.gitignore` already leaves out `.venv/`, `logs/` and other
   files that must not be uploaded.
3. Write a short summary (e.g. "Add 5 athletes"), click **Commit to main**, then **Push origin**.

## How starting works
`Start Athlete App.pyw` is a small window program that uses only the Python standard library, so it runs with any
installed Python. It:
1. creates `.venv` with Python 3.11/3.12 and installs `requirements.txt` when needed. It runs `py install 3.11`
   by itself if only another Python version is installed. It reinstalls when `requirements.txt` changes, and
   recreates `.venv` if it was copied from another computer;
2. starts Streamlit in the background on a free port (localhost only, settings in `.streamlit/config.toml`)
   and opens the browser;
3. stops the app when its window is closed. It can also put a Desktop shortcut in place.

A `.pyw` file is used instead of a `.bat` because Windows Smart App Control blocks downloaded `.bat` files.
The Desktop shortcut is created on the user's own computer, so Windows does not block it.
Everything is logged to `logs/launcher.log`. The face model (~300 MB) is downloaded from GitHub on first use
into `%USERPROFILE%\.insightface`.

## Layout
**The app**
| Path | Contents |
|---|---|
| `Start Athlete App.pyw` | One-click launcher (setup + start + stop) |
| `Start_App.bat`, `start_app.sh` | Backup ways to run the same launcher |
| `HOW_TO_USE.md` | Guide for end users |
| `.streamlit/config.toml` | App server settings (localhost only, no developer menus) |
| `assets/` | App icon |
| `src/app.py` | Streamlit browser app (recognize photos, add athletes, results, gallery) |
| `src/face_id.py` | `FaceID` class: detection, gallery management, recognition, CSV export |
| `src/run_local.py` | Command-line interface to the same functions |

**Data and results** (used by the app)
| Path | Contents |
|---|---|
| `data/raw/{headshots,action,team,prenationals}` | Original 2003 photos (headshots = gallery references, named `last, first.jpg`) |
| `data/new_photos/` | Photos to recognize (app uploads go here too) |
| `data/enroll/` | Extra reference photos, named `last, first.jpg` (created when needed) |
| `metadata/gallery.csv` + `gallery_embeddings.npy` | **The gallery** (one 512-number embedding per reference photo) |
| `metadata/new_photo_matches.csv` | Every face prediction made by the app |
| `results/image_summary.csv`, `results/athlete_appearances.csv` | Exported results (one row per photo / per athlete per photo) |
| `results/predictions/` | Photos with names drawn on the faces |
| `results/unknown_faces/` | Crops of unrecognized faces, for enrolling new people (created when needed) |

**Research history** (Colab notebooks and their outputs; not used by the app)
| Path | Contents |
|---|---|
| `notebooks/01_Dataset_Preparation.ipynb` | Builds the image inventory and upright copies (uses `src/build_dataset.py`) |
| `notebooks/02_face_recognition_clean.ipynb` | Face detection, first gallery, accuracy evaluation (outputs cleared to keep the repository small) |
| `notebooks/03_predict.ipynb` | Colab version of the app's recognition workflow |
| `src/build_dataset.py` | Image inventory script. **Note:** it rewrites `metadata/images.csv` (currently notebook 02's version) |
| `data/processed/oriented/` | Upright copies of the photos |
| `data/processed/detected_faces/` | Face crops found by notebook 02 |
| `data/annotations/labels.csv` | 100 face crops with the verified athlete (`true_athlete_id`): ground truth for measuring accuracy |
| `metadata/images.csv`, `faces.csv`, `face_embeddings.npy`, `race_matches.csv` | Notebook 02 inventory, detections, embeddings and matches |
| `metadata/gallery_ids2.npy`, `gallery_embs2.npy` | Notebook 02's gallery; the app uses it only if `gallery.csv` is missing |
| `metadata/athletes.csv`, `face_detection_classes.txt`, `image_review_queue.csv`, `inventory_incremental.csv`, `face_detections_incremental.csv` | Templates and lists from the first dataset-preparation step |

Paths inside the research files point to the Google Drive layout used in Colab (`/content/drive/...`).

## Command line
```powershell
.venv\Scripts\python.exe src\run_local.py sync        # add new headshots + data/enroll photos to the gallery
.venv\Scripts\python.exe src\run_local.py predict     # recognize new photos in data/new_photos
.venv\Scripts\python.exe src\run_local.py all --reprocess   # relabel everything
.venv\Scripts\python.exe src\run_local.py export      # rebuild the results CSVs
.venv\Scripts\python.exe src\run_local.py gallery     # list athletes
```
Add `--det-size 640 --no-rotate` for faster CPU runs on upright photos.

## Technical notes
- `requirements.txt` pins a version set that was tested together. NumPy must stay below 2 (insightface).
- **Import order matters on Windows:** `onnxruntime` must be imported before `pyarrow`
  (which `pandas` 3 and `streamlit` load). The reverse order crashes Python with an access violation.
  `app.py` and `face_id.py` therefore import `onnxruntime` first. Keep it that way in new scripts/notebooks.
- Match threshold: cosine similarity 0.40 by default; each athlete is assigned at most once per photo.
- Result CSVs store paths relative to the project folder, so they work on any computer.

## Data governance
The gallery contains biometric data of real athletes. Keep the repository private, use photos only with
the athletes' agreement, and have a human check names before publishing any labeled result.
Treat names read from name cards as candidates for human verification, not identity claims.
