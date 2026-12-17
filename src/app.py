"""
app.py - simple browser interface for the athlete face recognition.

Start it by double-clicking "Start Athlete App.pyw" (or its Desktop shortcut), or:
    .venv\\Scripts\\python.exe -m streamlit run src/app.py
"""
# onnxruntime must be loaded before pyarrow (pulled in by pandas/streamlit): on Windows the
# reverse order crashes Python with an access violation.
import onnxruntime  # noqa: F401
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from face_id import FaceID, athlete_id_from_name, list_images  # noqa: E402

ICON = HERE.parent / "assets/app.png"
st.set_page_config(page_title="Athlete Face Recognition", layout="wide",
                   page_icon=str(ICON) if ICON.exists() else None)
st.title("Athlete Face Recognition")
st.caption("**How it works:** 1. Add each athlete once with a headshot (tab *Add athletes*).  "
           "2. Drop race photos in *Recognize photos*.  3. See and download who is in which photo in *Results*.")

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    thr = st.slider("Match strictness", 0.25, 0.60, 0.40, 0.01,
                    help="Higher = fewer names but fewer mistakes. 0.40 worked well in testing.")
    orient = st.radio("Are your photos upright?",
                      ["Yes, upright (faster)", "Some may be sideways (slower)"])
    detail = st.radio("Face detail", ["Standard (faster)", "High (finds small faces, slower)"],
                      help="Use High if faces in the photos are small or far away and are being missed.")
    with st.expander("Advanced"):
        project = Path(st.text_input("Project folder", value=str(HERE.parent),
                                     help="Only change this if the photos and gallery are in another copy "
                                          "of the project.")).expanduser()

if not (project / "data").exists():
    st.error(f"This folder does not contain a 'data' folder: {project}\n\n"
             "Change the 'Project folder' under Advanced in the sidebar.")
    st.stop()


@st.cache_resource(show_spinner="Loading the face model (the first time can take a minute)...")
def load_fid(project_str, det_size, auto_rotate):
    return FaceID(project_str, det_size=det_size, auto_rotate=auto_rotate)


fid = load_fid(str(project), 640 if detail.startswith("Standard") else 1280, orient.startswith("Some"))
fid.thr = thr

with st.sidebar:
    st.metric("Athletes in gallery", len(fid.athletes()))
    if not fid.athletes():
        st.warning("The gallery is empty. Add headshots in the 'Add athletes' tab.")


# ----------------------------------------------------------------------------- helpers
def pretty(athlete_id):
    return str(athlete_id).replace("_", " ").title()


def clean_name(text):
    return re.sub(r'[\\/:*?"<>|]', "", text).strip()


def unique_path(folder, stem, suffix):
    folder.mkdir(parents=True, exist_ok=True)
    p, k = folder / f"{stem}{suffix}", 2
    while p.exists():
        p = folder / f"{stem} {k}{suffix}"
        k += 1
    return p


def run_with_progress(fn, label, **kw):
    bar = st.progress(0.0, text=label)

    def cb(done, total, key):
        bar.progress(min(done / max(total, 1), 1.0), text=f"{label} {done}/{total}  {key}")

    try:
        return fn(progress=cb, **kw)
    finally:
        bar.empty()


def latest_batch_files():
    d = fid.project / "results/batches"
    found = sorted(d.glob("image_summary_*.csv"), key=lambda p: p.stat().st_mtime) if d.exists() else []
    if not found:
        return None, None
    s = found[-1]
    return s, d / s.name.replace("image_summary", "athlete_appearances")


def show_batch(batch):
    if batch is None or batch.empty:
        st.info("No new photos to process (everything was already done).")
        return
    faces = batch[batch.athlete_id != "no_face"]
    named = faces[faces.athlete_id != "unknown"]
    c = st.columns(4)
    c[0].metric("Photos", batch.image.nunique())
    c[1].metric("Faces found", len(faces))
    c[2].metric("Athletes recognized", len(named))
    c[3].metric("Unknown faces", len(faces) - len(named))

    s, a = latest_batch_files()
    if s is not None and s.exists():
        d = st.columns(2)
        d[0].download_button("Download summary (CSV)", s.read_bytes(), file_name=s.name, mime="text/csv")
        if a.exists():
            d[1].download_button("Download athlete matches (CSV)", a.read_bytes(), file_name=a.name,
                                 mime="text/csv")

    keys = list(batch.image.unique())
    if len(keys) > 30:
        st.caption(f"Showing the first 30 of {len(keys)} photos. See all of them in the Results tab.")
    for key in keys[:30]:
        g = batch[batch.image == key]
        left, right = st.columns([3, 2])
        lp = fid._labeled_path(key)
        with left:
            if lp.exists():
                st.image(str(lp), caption=key)
        with right:
            f = g[g.athlete_id != "no_face"]
            if f.empty:
                st.write("No faces found in this photo.")
            else:
                st.dataframe(pd.DataFrame({
                    "Person": [("Unknown" if a == "unknown" else pretty(a)) for a in f.athlete_id],
                    "Similarity": f.similarity.round(2).values,
                }), hide_index=True)


def gallery_changed():
    st.session_state["gallery_changed"] = True


def labeled_image(path_text):
    """The labeled copy of a photo. Falls back to results/predictions/ when the CSV holds a path from
    another computer (e.g. the project was copied or shared)."""
    p = Path(str(path_text))
    if not p.is_absolute():
        p = fid.project / p
    if p.exists():
        return p
    return fid.pred_dir / re.split(r"[\\/]", str(path_text))[-1]


def open_folder_button(folder, label, key):
    """On Windows, a button that opens a folder in File Explorer (the app runs on this computer)."""
    if os.name == "nt" and st.button(label, key=key):
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)  # noqa: S606 - local folder only


# ----------------------------------------------------------------------------- banner
if st.session_state.get("gallery_changed"):
    st.info("The gallery was updated. Photos processed earlier keep their old labels until you relabel them.")
    if st.button("Relabel all photos now (can take a while)"):
        st.session_state["last_batch"] = run_with_progress(fid.run_all, "Relabeling", reprocess=True)
        st.session_state["gallery_changed"] = False
        st.success("All photos were relabeled. See the Recognize or Results tab.")

tab1, tab2, tab3, tab4 = st.tabs(["Recognize photos", "Add athletes", "Results", "Gallery"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    st.header("Recognize athletes in photos")
    uploaded = st.file_uploader("Drop photos here (you can select many)", type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True)
    c1, c2 = st.columns(2)
    go_up = c1.button("Recognize the uploaded photos", type="primary", disabled=not uploaded)
    go_folder = c2.button("Process new photos in the data/new_photos folder")

    with st.expander("Advanced: process the whole dataset"):
        st.write("Processes the original photos (action, team, prenationals) and the new photos.")
        redo = st.checkbox("Also redo photos that were already processed (slow)")
        go_all = st.button("Process everything")

    if go_up and uploaded:
        folder = fid.inbox / f"upload_{datetime.now():%Y%m%d_%H%M%S}"
        folder.mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            (folder / Path(f.name).name).write_bytes(f.getbuffer())
        st.session_state["last_batch"] = run_with_progress(fid.run_inbox, "Processing", folders=[folder])
    elif go_folder:
        st.session_state["last_batch"] = run_with_progress(fid.run_inbox, "Processing")
    elif go_all:
        st.session_state["last_batch"] = run_with_progress(fid.run_all, "Processing", reprocess=redo)

    show_batch(st.session_state.get("last_batch"))

# ----------------------------------------------------------------------------- tab 2
with tab2:
    st.header("Add athletes")
    what = st.radio("What do you want to add?",
                    ["A new athlete (headshot)", "Another photo of an existing athlete",
                     "A face the program could not name"], horizontal=True)

    if what.startswith("A new athlete"):
        st.write("Upload one clear, front-facing photo per athlete and check the names.")
        files = st.file_uploader("Headshots", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                                 key="headshot_upload")
        entries = []
        for i, f in enumerate(files or []):
            stem = Path(f.name).stem
            if "," in stem:
                last, first = [x.strip() for x in stem.split(",", 1)]
            else:
                parts = stem.replace("_", " ").split()
                first, last = (parts[0], " ".join(parts[1:])) if len(parts) > 1 else (stem, "")
            c = st.columns([1, 2, 2])
            c[0].image(f, width=90)
            fn = c[1].text_input("First name", value=first, key=f"hf_{i}_{f.name}")
            ln = c[2].text_input("Last name", value=last, key=f"hl_{i}_{f.name}")
            entries.append((f, clean_name(fn), clean_name(ln)))
        if entries and st.button("Add to gallery", type="primary"):
            existing, saved = set(fid.athletes()), []
            for f, fn, ln in entries:
                if not fn or not ln:
                    st.warning(f"{f.name}: enter first and last name.")
                    continue
                aid = athlete_id_from_name(f"{ln}, {fn}")
                if aid in existing:
                    st.warning(f"{pretty(aid)} is already in the gallery. Use 'Another photo of an existing athlete'.")
                    continue
                dest = fid.headshots / f"{ln}, {fn}{Path(f.name).suffix.lower()}"
                dest.write_bytes(f.getbuffer())
                saved.append((aid, dest))
            added = fid.sync_gallery() if saved else []
            for aid, dest in saved:
                if aid not in added:
                    dest.unlink(missing_ok=True)
                    st.error(f"No clear face found for {pretty(aid)}. Try a sharper, front-facing photo.")
            if added:
                st.success("Added: " + ", ".join(pretty(a) for a in added))
                gallery_changed()
                st.rerun()

    elif what.startswith("Another photo"):
        if not fid.athletes():
            st.info("The gallery is empty.")
        else:
            who = st.selectbox("Athlete", fid.athletes(), format_func=pretty)
            files = st.file_uploader("Photos of this athlete (one clear face each)", type=["jpg", "jpeg", "png"],
                                     accept_multiple_files=True, key="extra_upload")
            if files and st.button("Add photos", type="primary"):
                for f in files:
                    dest = unique_path(fid.enroll, who, Path(f.name).suffix.lower())
                    dest.write_bytes(f.getbuffer())
                before = len(fid.reg)
                fid.enroll_folder()
                n = len(fid.reg) - before
                if n:
                    st.success(f"Added {n} photo(s) for {pretty(who)}.")
                    gallery_changed()
                    st.rerun()
                else:
                    st.error("No clear face found in the photos. Try different ones.")

    else:
        st.write("These faces were seen in photos but not recognized. If one of them is a person you want to "
                 "add, pick a clear, front-facing face.")
        crops = sorted(fid.unk_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[:24]
        if not crops:
            st.info("No unknown faces saved yet. They appear here after you recognize photos.")
        else:
            cols = st.columns(6)
            for i, p in enumerate(crops):
                cols[i % 6].image(str(p), caption=str(i + 1))
            n = st.number_input("Face number to add", 1, len(crops), 1)
            p = crops[int(n) - 1]
            st.image(str(p), width=200)
            kind = st.radio("Who is it?", ["Someone already in the gallery", "A new person"], horizontal=True)
            if kind.startswith("Someone"):
                aid = st.selectbox("Athlete", fid.athletes(), format_func=pretty, key="unk_existing")
                stem = aid
            else:
                c = st.columns(2)
                fn, ln = clean_name(c[0].text_input("First name", key="unk_fn")), clean_name(c[1].text_input("Last name", key="unk_ln"))
                stem = f"{ln}, {fn}"
                aid = athlete_id_from_name(stem) if fn and ln else None
            if st.button("Add this face", type="primary", disabled=not aid):
                dest = unique_path(fid.enroll, stem, ".jpg")
                shutil.copy(p, dest)
                before = len(fid.reg)
                fid.enroll_folder()
                if len(fid.reg) > before:
                    p.unlink(missing_ok=True)
                    st.success(f"Added to {pretty(aid)}.")
                    gallery_changed()
                    st.rerun()
                else:
                    dest.unlink(missing_ok=True)
                    st.error("The program could not use this face. Pick a clearer one.")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.header("Results")
    sp, ap = fid.project / "results/image_summary.csv", fid.project / "results/athlete_appearances.csv"
    if not sp.exists() or not ap.exists():
        st.info("No results yet. Recognize some photos first.")
    else:
        summary, appear = pd.read_csv(sp).fillna(""), pd.read_csv(ap)
        d = st.columns(3)
        d[0].download_button("Download all photos (CSV)", sp.read_bytes(), file_name=sp.name, mime="text/csv")
        d[1].download_button("Download athlete matches (CSV)", ap.read_bytes(), file_name=ap.name, mime="text/csv")
        with d[2]:
            open_folder_button(fid.pred_dir, "Open the folder with labeled photos", "open_pred")

        pick = st.multiselect("Show only photos that contain", sorted(appear.person.unique()))
        view = summary
        if pick:
            ids = set(appear[appear.person.isin(pick)].image_id)
            view = summary[summary.image_id.isin(ids)]
        st.write(f"{len(view)} photos")
        st.dataframe(view[["image_id", "n_faces", "n_recognized", "n_unknown", "people", "similarities"]],
                     hide_index=True, width="stretch")

        st.subheader("Photos per athlete")
        st.bar_chart(appear.groupby("person").image_id.nunique().sort_values(ascending=False))

        if len(view):
            st.subheader("View a photo")
            sel = st.selectbox("Photo", view.image_id.tolist())
            row = view[view.image_id == sel].iloc[0]
            lp = labeled_image(row.labeled_image_path)
            if lp.exists():
                st.image(str(lp), caption=f"{row.people or 'nobody recognized'}")

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.header("Gallery")
    if not fid.athletes():
        st.info("The gallery is empty.")
    else:
        heads = {}
        for p in list_images(fid.headshots):
            heads.setdefault(athlete_id_from_name(p.stem), p)
        counts = fid.reg.groupby("athlete_id").size()
        cols = st.columns(6)
        for i, a in enumerate(fid.athletes()):
            with cols[i % 6]:
                if a in heads:
                    st.image(str(heads[a]), width=110)
                st.caption(f"{pretty(a)} ({counts.get(a, 0)})")
        st.caption("The number is how many reference photos each athlete has.")

        with st.expander("Remove an athlete"):
            rm = st.selectbox("Athlete to remove", fid.athletes(), format_func=pretty, key="rm_sel")
            sure = st.checkbox("I understand this removes the athlete from the gallery")
            if st.button("Remove", disabled=not sure):
                fid.remove_athlete(rm)
                gallery_changed()
                st.rerun()
