"""
run_local.py - run the athlete recognition from a terminal (no Colab needed).

Put this file in  CrossCountry_AI/src/  next to face_id.py. The project folder is detected
automatically (the parent of src/), or pass --project.

Examples (run from anywhere):
    python src/run_local.py sync                 # add new headshots (data/raw/headshots) + data/enroll files
    python src/run_local.py predict              # recognize NEW photos in data/new_photos, write CSVs
    python src/run_local.py all                  # original dataset + new photos
    python src/run_local.py all --reprocess      # relabel everything (after adding athletes / changing --thr)
    python src/run_local.py export               # rebuild the CSVs from saved predictions
    python src/run_local.py gallery              # list athletes in the gallery
    python src/run_local.py enroll-team          # add team-photo references (check labels first)
    python src/run_local.py remove jess_bates    # remove an athlete from the gallery
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Athlete face recognition (local)")
    ap.add_argument("command", choices=["sync", "predict", "all", "export", "gallery", "enroll-team", "remove"])
    ap.add_argument("name", nargs="?", help="athlete id, for the 'remove' command (e.g. jess_bates)")
    ap.add_argument("--project", default=str(HERE.parent), help="path to the CrossCountry_AI folder")
    ap.add_argument("--thr", type=float, default=0.40, help="minimum similarity to name a face (default 0.40)")
    ap.add_argument("--reprocess", action="store_true", help="relabel photos that were already processed")
    ap.add_argument("--no-rotate", action="store_true", help="skip the 4-rotation search (faster if photos are upright)")
    ap.add_argument("--det-size", type=int, default=1280, help="detector resolution; 640 is faster on CPU")
    args = ap.parse_args()

    project = Path(args.project).expanduser().resolve()
    if not (project / "data").exists():
        sys.exit(f"Project folder not found or missing 'data/': {project}\nUse --project <path>")

    sys.path.insert(0, str(HERE))
    from face_id import FaceID

    fid = FaceID(project, thr=args.thr, det_size=args.det_size, auto_rotate=not args.no_rotate)

    if args.command == "sync":
        fid.sync_gallery()
        fid.enroll_folder()
    elif args.command == "predict":
        fid.run_inbox(reprocess=args.reprocess)
    elif args.command == "all":
        fid.run_all(reprocess=args.reprocess)
    elif args.command == "export":
        fid.export_csv()
    elif args.command == "gallery":
        for a in fid.athletes():
            print(f"{a}  ({(fid.g_ids == a).sum()} reference photos)")
    elif args.command == "enroll-team":
        fid.enroll_from_team()
    elif args.command == "remove":
        if not args.name:
            sys.exit("Usage: run_local.py remove <athlete_id>")
        fid.remove_athlete(args.name)


if __name__ == "__main__":
    main()
