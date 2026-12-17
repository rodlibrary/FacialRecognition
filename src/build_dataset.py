"""Build reproducible image metadata for a Cross Country 2003 photo catalog.

Run: python src/build_dataset.py
Run with existing collection: python src/build_dataset.py --source 'C:/path/to/collection'
Optionally specify --output other/project/path.
Does not infer personal identity from images or alter original photos.
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from PIL import Image, ImageOps

CATEGORIES = ('headshots', 'action', 'team', 'prenationals')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}
FIELDS = ['image_id', 'relative_path', 'original_filename', 'category', 'event_id', 'sport', 'season', 'width', 'height', 'sha256', 'duplicate_of', 'split', 'rotation_ccw_degrees', 'annotation_status', 'notes']
FACE_FIELDS = ['annotation_id','image_id','x_min','y_min','x_max','y_max','face_visibility','pose','review_status','athlete_id','label_source','notes']
ATHLETE_FIELDS = ['athlete_id','full_name','sport','season','name_source','verified_by','verification_status','notes']

def classify(path: Path):
    s = str(path).lower().replace(' ', '').replace('_', '').replace('&', '')
    if 'prenational' in s: return 'prenationals'
    if 'team' in s: return 'team'
    if 'mug' in s or 'headshot' in s or 'color' in s or 'bw' in s: return 'headshots'
    if 'action' in s or 'faux' in s: return 'action'
    return None

def get_rotation(category):
    # Verified only for the four examples. For imported images default to no manual rotation.
    return 0

def writecsv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)

def build(root, source=None, make_oriented=False):
    root = Path(root).resolve()
    candidates = []
    if source:
        src=Path(source).resolve()
        if not src.exists(): raise FileNotFoundError(src)
        for p in src.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT and classify(p.relative_to(src)):
                candidates.append((p, src))
    else:
        src=root/'data'/'raw'
        for p in src.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT:
                candidates.append((p, src))
    candidates.sort(key=lambda t: str(t[0]).lower())
    rows=[]; hashes={}
    orientation_overrides = {
        '03 x country mugs001.jpg': 90,
        '03 faux xcountry action001.jpg': 90,
        '03 prenational xc001.jpg': 90,
    }
    for index,(p,base) in enumerate(candidates, 1):
        relative = p.relative_to(base)
        category=classify(relative)
        if category is None: continue
        with Image.open(p) as image:
            corrected=ImageOps.exif_transpose(image)
            rotation=orientation_overrides.get(p.name.lower(),get_rotation(category))
            if rotation: corrected=corrected.rotate(rotation,expand=True)
            w,h=corrected.size
            if make_oriented:
                target=root/'data'/'processed'/'oriented'/category/(p.stem+'.jpg')
                target.parent.mkdir(parents=True,exist_ok=True)
                corrected.convert('RGB').save(target,quality=95)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        dup=hashes.get(digest,'')
        image_id=f'IMG{index:05d}'
        hashes.setdefault(digest,image_id)
        group={'headshots':'headshot_session_2003','action':'faux_action_2003','team':'team_session_2003','prenationals':'prenationals_2003'}[category]
        rows.append(dict(image_id=image_id,relative_path=str(relative).replace('\\','/'),original_filename=p.name,category=category,event_id=group,sport='cross_country',season=2003,width=w,height=h,sha256=digest,duplicate_of=dup,split='test' if category=='prenationals' else 'development',rotation_ccw_degrees=rotation,annotation_status='not_started',notes=''))
    metadata=root/'metadata'
    writecsv(metadata/'images.csv',FIELDS,rows)
    if not (metadata/'faces.csv').exists(): writecsv(metadata/'faces.csv',FACE_FIELDS,[])
    if not (metadata/'athletes.csv').exists(): writecsv(metadata/'athletes.csv',ATHLETE_FIELDS,[])
    if not (metadata/'face_detection_classes.txt').exists(): (metadata/'face_detection_classes.txt').write_text('0 face\n',encoding='utf-8')
    print(f'Indexed {len(rows)} images; test={sum(r["split"]=="test" for r in rows)}; metadata at {metadata}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',help='Collection folder to scan recursively; leaves originals untouched')
    ap.add_argument('--output',default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--make-oriented',action='store_true',help='Create oriented JPEG derivatives; original files are never changed')
    a=ap.parse_args()
    build(a.output,a.source,a.make_oriented)
