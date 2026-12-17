"""
face_id.py - recognize athletes in photos using InsightFace (ArcFace) embeddings.

No training is involved. The "knowledge" about athletes is the gallery:
one embedding (512 numbers) per reference photo, stored in metadata/.
Adding an athlete = computing one embedding and appending it.

Folders (relative to PROJECT):
    data/raw/headshots/    one headshot per athlete, named "last, first.jpg"
    data/new_photos/       photos to recognize (subfolders are fine)
    metadata/gallery.csv + gallery_embeddings.npy   the gallery (created automatically)
    metadata/new_photo_matches.csv                  predictions
    data/enroll/           extra reference photos, named "last, first.jpg" (also for people without a headshot)
    results/predictions/   labeled copies of the photos
    results/unknown_faces/ crops of faces the model could not name (use them to enroll new people)
"""
# onnxruntime must be loaded before pyarrow (pulled in by pandas/streamlit): on Windows the
# reverse order crashes Python with an access violation.
import onnxruntime  # noqa: F401
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png"}
ROTATIONS = [None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180]


# ----------------------------------------------------------------------------- helpers
def list_images(folder):
    """Sorted list of image files under a folder (subfolders included)."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def athlete_id_from_name(stem):
    """'bates, jess' -> 'jess_bates'. A trailing number is ignored ('bates, jess 2' -> 'jess_bates')."""
    stem = re.sub(r"[\s_\-]+\d+$", "", stem.strip())
    if "," in stem:
        last, first = [s.strip() for s in stem.split(",", 1)]
        stem = f"{first} {last}"
    return re.sub(r"\s+", "_", stem.strip().lower())


def load_image(path):
    """Read an image as BGR with EXIF rotation applied."""
    pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _show(img, width=1400):
    k = width / max(img.shape[:2])
    img = cv2.resize(img, None, fx=k, fy=k)
    try:
        from google.colab.patches import cv2_imshow
        cv2_imshow(img)
    except ImportError:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 8)); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.axis("off"); plt.show()


# ----------------------------------------------------------------------------- main class
class FaceID:
    def __init__(self, project, thr=0.40, min_face=40, det_min=0.5, model_name="buffalo_l",
                 det_size=1280, auto_rotate=True):
        """det_size: detector resolution (smaller = faster, finds fewer small faces; 640 is a good CPU setting).
        auto_rotate: try 4 rotations per photo (4x slower; turn off if your photos are already upright)."""
        from insightface.app import FaceAnalysis
        import onnxruntime as ort
        self.project = Path(project)
        self.thr, self.min_face, self.det_min = thr, min_face, det_min
        self.det_size, self.auto_rotate = (det_size, det_size), auto_rotate

        self.headshots = self.project / "data/raw/headshots"
        self.inbox     = self.project / "data/new_photos"
        self.data_dir  = self.project / "data"
        self.meta      = self.project / "metadata"
        self.pred_dir  = self.project / "results/predictions"
        self.enroll    = self.project / "data/enroll"
        self.unk_dir   = self.project / "results/unknown_faces"
        self.pred_csv  = self.meta / "new_photo_matches.csv"
        self.reg_csv   = self.meta / "gallery.csv"
        self.reg_npy   = self.meta / "gallery_embeddings.npy"
        for p in (self.headshots, self.inbox, self.meta, self.pred_dir, self.enroll, self.unk_dir):
            p.mkdir(parents=True, exist_ok=True)

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.ctx_id = 0 if "CUDAExecutionProvider" in providers else -1     # -1 = CPU
        print("Running on", "GPU (CUDA)" if self.ctx_id == 0 else "CPU")
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self._prepare()
        self._load_gallery()

    # ------------------------------------------------------------------ model settings
    def _prepare(self, det_size=None, det_thresh=None):
        self.app.prepare(ctx_id=self.ctx_id, det_size=det_size or self.det_size,
                         det_thresh=det_thresh or self.det_min)

    # ------------------------------------------------------------------ gallery storage
    def _load_gallery(self):
        legacy_ids, legacy_embs = self.meta / "gallery_ids2.npy", self.meta / "gallery_embs2.npy"
        if self.reg_csv.exists() and self.reg_npy.exists():
            self.reg  = pd.read_csv(self.reg_csv)
            self.embs = np.load(self.reg_npy).astype("float32")
        elif legacy_ids.exists() and legacy_embs.exists():          # migrate the old notebook's gallery
            ids = np.load(legacy_ids, allow_pickle=True).astype(str)
            self.reg  = pd.DataFrame({"athlete_id": ids, "source": "legacy", "file": ""})
            self.embs = np.load(legacy_embs).astype("float32")
            self._save_gallery()
            print("Migrated the existing gallery from the notebook files.")
        else:
            self.reg  = pd.DataFrame(columns=["athlete_id", "source", "file"])
            self.embs = np.zeros((0, 512), dtype="float32")
        assert len(self.reg) == len(self.embs), "gallery.csv and gallery_embeddings.npy are out of sync"
        self.summary()

    def _save_gallery(self):
        self.reg.to_csv(self.reg_csv, index=False)
        np.save(self.reg_npy, self.embs)

    @property
    def g_ids(self):
        return self.reg.athlete_id.astype(str).values

    def summary(self):
        n = len(set(self.g_ids))
        print(f"Gallery: {len(self.reg)} embeddings for {n} athletes")

    def athletes(self):
        return sorted(set(self.g_ids))

    # ------------------------------------------------------------------ adding athletes
    def _headshot_embedding(self, path):
        """Embedding of the largest face in a close-up photo (retries with padding)."""
        img = load_image(path)
        try:
            for det_size, pad in [((640, 640), 0.0), ((640, 640), 0.4), ((1280, 1280), 0.4)]:
                self._prepare(det_size, det_thresh=0.3)
                im = img
                if pad:
                    p = int(max(img.shape[:2]) * pad)
                    im = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
                faces = self.app.get(im)
                if faces:
                    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    return f.normed_embedding
            return None
        finally:
            self._prepare()

    def _append(self, athlete_id, emb, source, file):
        self.reg = pd.concat([self.reg, pd.DataFrame([{"athlete_id": athlete_id, "source": source, "file": file}])],
                             ignore_index=True)
        self.embs = np.vstack([self.embs, emb[None].astype("float32")])

    def sync_gallery(self):
        """Add every headshot in data/raw/headshots whose athlete is not in the gallery yet."""
        known, added = set(self.g_ids), []
        for p in list_images(self.headshots):
            aid = athlete_id_from_name(p.stem)
            if aid in known:
                continue
            emb = self._headshot_embedding(p)
            if emb is None:
                print("NO FACE FOUND in", p.name, "- use a clearer photo")
                continue
            self._append(aid, emb, "headshot", p.name)
            known.add(aid); added.append(aid)
        if added:
            self._save_gallery()
        print("Added:", added if added else "nothing new")
        self.summary()
        return added

    def add_reference(self, path, athlete_id=None):
        """Add an extra reference photo (one main face) for an athlete, e.g. a good race photo."""
        path = Path(path)
        aid = athlete_id or athlete_id_from_name(path.stem)
        emb = self._headshot_embedding(path)
        if emb is None:
            raise ValueError(f"No face found in {path.name}")
        self._append(aid, emb, "reference", path.name)
        self._save_gallery()
        print(f"Added reference for {aid}")
        self.summary()

    def enroll_folder(self, folder=None):
        """Add every photo in data/enroll as a reference. Files are named "last, first.jpg"
        ("last, first 2.jpg" for a second photo of the same person). Works for people with no
        headshot too. Files already enrolled are skipped."""
        folder = Path(folder) if folder else self.enroll
        done, added = set(self.reg.file.astype(str)), []
        for p in list_images(folder):
            if p.name in done:
                continue
            emb = self._headshot_embedding(p)
            if emb is None:
                print("NO FACE FOUND in", p.name); continue
            aid = athlete_id_from_name(p.stem)
            self._append(aid, emb, "enroll", p.name)
            added.append(aid)
        if added:
            self._save_gallery()
        print("Enrolled:", added if added else "nothing new")
        self.summary()
        return added

    def enroll_from_team(self, folder=None, thr=0.50):
        """Use team photos to give each athlete an outdoor reference. Only faces already named with
        similarity >= thr are added, and each face is added once. Check the labels first (review the
        drawn photos), since a wrong name here would pollute the gallery."""
        folder = Path(folder) if folder else self.project / "data/raw/team"
        done, added = set(self.reg.file.astype(str)), []
        for p in list_images(folder):
            res, _ = self.recognize_image(p, thr=thr)
            for i, row in res[res.athlete_id != "unknown"].iterrows():
                key = f"team/{p.relative_to(folder).as_posix()}#{i}"
                if key in done:
                    continue
                self._append(row.athlete_id, self._last_embs[i], "team", key)
                added.append(row.athlete_id)
        if added:
            self._save_gallery()
        print(f"Added {len(added)} team references")
        self.summary()
        return added

    def remove_athlete(self, athlete_id):
        """Remove all gallery rows for an athlete (use before re-adding a corrected headshot)."""
        keep = (self.reg.athlete_id != athlete_id).values
        print(f"Removed {(~keep).sum()} rows for {athlete_id}")
        self.reg, self.embs = self.reg[keep].reset_index(drop=True), self.embs[keep]
        self._save_gallery()
        self.summary()

    # ------------------------------------------------------------------ recognition
    def _detect_oriented(self, img, auto_rotate):
        best = None
        for code in (ROTATIONS if auto_rotate else [None]):
            im = img if code is None else cv2.rotate(img, code)
            faces = [f for f in self.app.get(im) if f.det_score >= self.det_min]
            score = sum(f.det_score for f in faces)
            if best is None or score > best[0]:
                best = (score, im, faces)
        return best[1], best[2]

    def recognize_image(self, path, thr=None, auto_rotate=None):
        """Return (DataFrame with one row per face, annotated image)."""
        auto_rotate = self.auto_rotate if auto_rotate is None else auto_rotate
        if len(self.embs) == 0:
            raise RuntimeError("The gallery is empty. Add headshots and run sync_gallery().")
        thr = self.thr if thr is None else thr
        img, faces = self._detect_oriented(load_image(path), auto_rotate)
        self._last_img, self._last_embs = img, {}

        rows = []
        for f in faces:
            x1, y1, x2, y2 = f.bbox.astype(int).clip(min=0)
            rows.append(dict(x1=x1, y1=y1, x2=x2, y2=y2, det_score=float(f.det_score),
                             face_size=int(min(x2 - x1, y2 - y1)),
                             athlete_id="unknown", similarity=np.nan, margin=np.nan))
        res = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2", "det_score", "face_size",
                                          "athlete_id", "similarity", "margin"])
        if len(res):
            ok = res[res.face_size >= self.min_face]
            if len(ok):
                ids, names = self.g_ids, self.athletes()
                e = np.stack([faces[i].normed_embedding for i in ok.index])
                self._last_embs = dict(zip(ok.index, e))
                sims = e @ self.embs.T
                S = np.stack([sims[:, ids == a].max(axis=1) for a in names], axis=1)
                for r, c in zip(*linear_sum_assignment(-S)):     # each athlete once per photo
                    i = ok.index[r]
                    res.loc[i, "similarity"] = S[r, c]
                    if S.shape[1] > 1:
                        res.loc[i, "margin"] = S[r, c] - np.delete(S[r], c).max()
                    if S[r, c] >= thr:
                        res.loc[i, "athlete_id"] = names[c]
        return res, self._annotate(img, res)

    @staticmethod
    def _annotate(img, res):
        out, s = img.copy(), max(img.shape[:2]) / 1500
        for f in res.itertuples():
            unk = f.athlete_id == "unknown"
            col = (0, 0, 255) if unk else (0, 200, 0)
            cv2.rectangle(out, (f.x1, f.y1), (f.x2, f.y2), col, max(2, int(3 * s)))
            label = "?" if unk else f"{f.athlete_id} {f.similarity:.2f}"
            cv2.putText(out, label, (f.x1, max(20, f.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9 * s, col, max(2, int(2 * s)))
        return out

    def _rel(self, path):
        """Path relative to the project folder (forward slashes), so the CSV files work on any computer.
        Paths outside the project are kept as they are."""
        p = Path(str(path))
        try:
            return p.resolve().relative_to(self.project.resolve()).as_posix()
        except (ValueError, OSError):
            return str(path)

    def _labeled_path(self, key):
        return self.pred_dir / (re.sub(r"[^\w\-]+", "_", Path(key).with_suffix("").as_posix()) + "_labeled.jpg")

    # ------------------------------------------------------------------ inbox workflow
    def _key(self, p):
        """Unique id of a photo: path relative to data/new_photos, or relative to data/ for other folders."""
        p = Path(p)
        try:
            return p.relative_to(self.inbox).as_posix()
        except ValueError:
            return p.relative_to(self.data_dir).as_posix()

    def run_all(self, reprocess=False, show=False, thr=None, progress=None):
        """Process the original dataset (data/raw/action, team, prenationals) AND data/new_photos,
        then write the CSV files. Headshots are references, so they are not included.
        Use reprocess=True to relabel everything (e.g. after adding athletes or changing thr)."""
        folders = [self.data_dir / "raw" / c for c in ("action", "team", "prenationals")] + [self.inbox]
        return self.run_inbox(thr=thr, reprocess=reprocess, show=show, folders=folders, progress=progress)

    def run_inbox(self, thr=None, reprocess=False, show=False, save_unknown=True, unknown_min=80, folders=None,
                  progress=None):
        """Predict every photo in data/new_photos (or in `folders`) that has not been processed yet.
        progress: optional function(done, total, key), called before each photo (used by the app's progress bar)."""
        folders = [Path(f) for f in folders] if folders else [self.inbox]
        old = pd.read_csv(self.pred_csv) if (self.pred_csv.exists() and not reprocess) else pd.DataFrame()
        done = set(old.image) if len(old) else set()
        todo = [p for f in folders if f.exists() for p in list_images(f) if self._key(p) not in done]
        print(f"{len(todo)} new photos ({len(done)} already processed)")

        new_rows = []
        for n_done, p in enumerate(tqdm(todo)):
            key = self._key(p)
            if progress:
                progress(n_done, len(todo), key)
            try:
                res, out = self.recognize_image(p, thr=thr)
            except Exception as e:
                print("FAILED:", key, e); continue
            cv2.imwrite(str(self._labeled_path(key)), out)
            if save_unknown:                      # crops of unnamed faces, for enrolling new people
                for i, r in res[(res.athlete_id == "unknown") & (res.face_size >= unknown_min)].iterrows():
                    crop = self._last_img[r.y1:r.y2, r.x1:r.x2]
                    cv2.imwrite(str(self.unk_dir / (self._labeled_path(key).stem.replace("_labeled", "") + f"__{i}.jpg")), crop)
            if show:
                print(key); _show(out)
            if res.empty:
                res = pd.DataFrame([dict(athlete_id="no_face")])   # remembered, so it is not reprocessed
            res.insert(0, "image", key)
            res.insert(1, "path", self._rel(p))
            new_rows.append(res)

        if progress:
            progress(len(todo), len(todo), "done")
        if not new_rows:
            return pd.DataFrame()
        batch = pd.concat(new_rows, ignore_index=True)
        pd.concat([old, batch], ignore_index=True).to_csv(self.pred_csv, index=False)

        named = batch[~batch.athlete_id.isin(["unknown", "no_face"])]
        print("\nAthletes found in this batch:")
        print(named.athlete_id.value_counts().to_string() if len(named) else "none")
        self.export_csv()                                                    # all photos
        self.export_csv(batch=batch, tag=datetime.now().strftime("%Y%m%d_%H%M%S"))  # only this run
        return batch

    def export_csv(self, out_dir=None, batch=None, tag=None):
        """Write two CSV files from the saved predictions (results/ by default):

        image_summary.csv      one row per image: image_id, image_path, n_faces, n_recognized, n_unknown,
                               people, athlete_ids, similarities (people / ids / similarities are
                               in the same order, separated by "; ", best match first)
        athlete_appearances.csv one row per athlete per image: the list of which photos each athlete is in

        By default every processed photo is included. Pass batch=<DataFrame returned by run_inbox /
        run_all> and tag="name" to export only that batch to results/batches/<file>_<tag>.csv
        """
        df = pd.read_csv(self.pred_csv)
        if batch is not None:
            df = df[df.image.isin(set(batch.image))]
        if out_dir:
            out_dir = Path(out_dir)
        else:
            out_dir = self.project / "results" / ("batches" if tag else "")
        out_dir.mkdir(parents=True, exist_ok=True)
        sfx = f"_{tag}" if tag else ""
        pretty = lambda a: a.replace("_", " ").title()
        image_id = lambda k: Path(k).with_suffix("").as_posix()

        rows, long_rows = [], []
        for key, g in df.groupby("image", sort=True):
            path = g.path.dropna().iloc[0] if ("path" in g and g.path.notna().any()) else self.inbox / key
            path = self._rel(path)
            faces = g[g.athlete_id != "no_face"]
            named = faces[faces.athlete_id != "unknown"].sort_values("similarity", ascending=False)
            rows.append(dict(
                image_id=image_id(key),
                image_path=path,
                n_faces=len(faces),
                n_recognized=len(named),
                n_unknown=len(faces) - len(named),
                people="; ".join(pretty(a) for a in named.athlete_id),
                athlete_ids="; ".join(named.athlete_id),
                similarities="; ".join(f"{x:.3f}" for x in named.similarity),
                labeled_image_path=self._rel(self._labeled_path(key)),
            ))
            for r in named.itertuples():
                long_rows.append(dict(athlete_id=r.athlete_id, person=pretty(r.athlete_id),
                                      image_id=image_id(key), image_path=path,
                                      similarity=round(float(r.similarity), 3),
                                      margin=round(float(r.margin), 3) if pd.notna(r.margin) else np.nan,
                                      face_size=int(r.face_size)))

        summary = pd.DataFrame(rows)
        appear = pd.DataFrame(long_rows, columns=["athlete_id", "person", "image_id", "image_path",
                                                  "similarity", "margin", "face_size"])
        appear = appear.sort_values(["athlete_id", "image_id"]).reset_index(drop=True)
        summary.to_csv(out_dir / f"image_summary{sfx}.csv", index=False)
        appear.to_csv(out_dir / f"athlete_appearances{sfx}.csv", index=False)
        print(f"Saved {out_dir/f'image_summary{sfx}.csv'} ({len(summary)} images)")
        print(f"Saved {out_dir/f'athlete_appearances{sfx}.csv'} ({len(appear)} athlete-photo matches)")
        return summary, appear

    def show_predictions(self, image=None, only_named=False, max_images=10):
        """Display saved labeled images with their prediction tables."""
        from IPython.display import display
        df = pd.read_csv(self.pred_csv)
        shown = 0
        for key in ([image] if image else df.image.unique().tolist()):
            g = df[df.image == key]
            if only_named and g[~g.athlete_id.isin(["unknown", "no_face"])].empty:
                continue
            lp = self._labeled_path(key)
            if not lp.exists():
                print("Missing labeled image for", key); continue
            print("\n" + key)
            _show(cv2.imread(str(lp)), 1200)
            display(g[["athlete_id", "similarity", "margin", "face_size"]].round(2))
            shown += 1
            if shown >= max_images:
                break
