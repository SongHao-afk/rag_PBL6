# ===== Kaggle cell: tải và chuẩn hoá bộ Zenodo 8041387 "Phishing Website Dataset" (CC BY 4.0) =====
# Nguồn: https://zenodo.org/records/8041387  (5.244 hợp lệ + 5.151 phishing, 86 thương hiệu, quét năm 2023)
# Cách dùng: Settings > Internet: ON, dán cả file này vào một cell rồi chạy. Chạy lại được:
# file zip nào đã xử lý xong sẽ được bỏ qua.
# Kết quả (cùng cấu trúc với PBL6: mỗi mẫu một thư mục, có page.html + screenshot):
#   /kaggle/working/zenodo8041387/{benign,phishing}/<sample_id>/page.html
#   /kaggle/working/zenodo8041387/{benign,phishing}/<sample_id>/screenshot.jpg   (đã đưa về khung 1440x900)
#   /kaggle/working/zenodo8041387_manifest.csv
# Mỗi lần chỉ giữ một file zip trong thư mục tạm, xử lý xong thì xoá.
import hashlib, io, json, math, re, shutil, tempfile, time, urllib.request, zipfile
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np, pandas as pd
from PIL import Image

RECORD = 8041387
API = f'https://zenodo.org/api/records/{RECORD}'
OUT = Path('/kaggle/working/zenodo8041387')
MANIFEST = OUT.parent / 'zenodo8041387_manifest.csv'
TMP = Path(tempfile.gettempdir()) / 'zenodo_dl'
MAX_PHISHING_ZIPS = None   # None = cả 11 file phishing (~9,6 GB tải về)
MAX_BENIGN_ZIPS = None     # None = cả 11 file hợp lệ (~28,7 GB tải về); đặt 4-5 nếu cần nhanh
VIEW_W, VIEW_H = 1440, 900  # giống viewport của safe_crawler trong backend
JPEG_QUALITY = 92
MAX_MEMBER_BYTES = 30_000_000  # bỏ qua file bên trong zip lớn bất thường
SHOT_CHOICES = ('screenshots/original_js_on.jpg', 'screenshots/index_js_on.jpg', 'screenshots/original_js_off.jpg')
UA = {'User-Agent': 'kaggle-dataset-prep'}
ID_RE = re.compile(r'^[0-9a-f]{24}$')
PW_RE = re.compile(rb'type\s*=\s*["\']?password', re.I)

for p in (OUT / 'benign', OUT / 'phishing', OUT / '_parts', OUT / '_done', TMP):
    p.mkdir(parents=True, exist_ok=True)


def viewport_view(im):
    """Ảnh chụp kích thước bất kỳ -> giống ảnh crawler: rộng 1440, lấy phần 900 px đầu trang, thiếu thì nền trắng."""
    im = im.convert('RGB')
    w, h = im.size
    scale = VIEW_W / w
    top_h = min(h, math.ceil(VIEW_H / scale))
    new_h = min(VIEW_H, max(1, round(top_h * scale)))
    top = im.crop((0, 0, w, top_h)).resize((VIEW_W, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (VIEW_W, VIEW_H), 'white')
    canvas.paste(top, (0, 0))
    return canvas


def dhash(im, size=8):
    g = np.asarray(im.convert('L').resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f'{int("".join("1" if b else "0" for b in bits), 2):016x}'


record = json.load(urllib.request.urlopen(urllib.request.Request(API, headers=UA), timeout=60))
FILES = {f['key']: f for f in record['files']}


def fetch(key, dest, tries=3):
    f = FILES[key]
    url, size = f['links']['self'], int(f['size'])
    md5_expected = (f.get('checksum') or '').removeprefix('md5:') or None
    for attempt in range(1, tries + 1):
        try:
            t0, md5, done, report = time.time(), hashlib.md5(), 0, 0.1
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(dest, 'wb') as fh:
                while chunk := r.read(1 << 22):
                    fh.write(chunk); md5.update(chunk); done += len(chunk)
                    if size and done / size >= report:
                        print(f'    {key}: {done / size:4.0%}  {done / 1e6 / max(time.time() - t0, 1e-6):.0f} MB/s', flush=True)
                        report += 0.1
            if done != size:
                raise IOError(f'kích thước {done} khác {size}')
            if md5_expected and md5.hexdigest() != md5_expected:
                raise IOError('md5 không khớp')
            return
        except Exception as exc:
            print(f'    lỗi lần {attempt}: {exc}')
            dest.unlink(missing_ok=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f'không tải được {key}')


# 1) Metadata: URL, domain, ngày quét, thương hiệu bị giả mạo
meta = []
for key, label in (('phishing.csv', 1), ('not-phishing.csv', 0)):
    dest = OUT / key
    if not dest.exists():
        print('tải', key); fetch(key, dest)
    cols = {'_id', 'url', 'domain', 'scan_date', 'language', 'brands'}
    df = pd.read_csv(dest, usecols=lambda c: c in cols, dtype=str, keep_default_na=False)
    df['label_csv'] = label
    meta.append(df)
meta = pd.concat(meta, ignore_index=True)
meta['brands'] = meta.get('brands', pd.Series('', index=meta.index)).fillna('')
meta = meta[meta['_id'].str.match(ID_RE)].drop_duplicates('_id').rename(columns={'_id': 'sample_id'})
print('metadata:', meta.label_csv.value_counts().to_dict())


# 2) Từng file zip: lấy original.html + ảnh chụp, đưa ảnh về khung 1440x900
def process_zip(key, label):
    marker = OUT / '_done' / f'{key}.ok'
    if marker.exists():
        print('bỏ qua (đã xong):', key); return
    size = int(FILES[key]['size'])
    free = shutil.disk_usage(TMP).free
    if free < size * 1.1:
        raise RuntimeError(f'thiếu chỗ trống ở {TMP}: cần {size / 1e9:.1f} GB, còn {free / 1e9:.1f} GB')
    zpath = TMP / key
    print(f'tải {key} ({size / 1e9:.2f} GB)')
    fetch(key, zpath)
    root = OUT / ('phishing' if label else 'benign')
    rows = []
    with zipfile.ZipFile(zpath) as z:
        sites = {}
        for n in z.infolist():
            parts = n.filename.split('/')
            if len(parts) >= 2 and ID_RE.match(parts[0]) and not n.is_dir() and 'assets' not in parts:
                sites.setdefault(parts[0], {})['/'.join(parts[1:])] = n
        for sid, m in sites.items():
            row = dict(sample_id=sid, label=label, zip=key, html_path='', image_path='', orig_w=0, orig_h=0,
                       image_ok=0, gray_std=0.0, html_bytes=0, has_password=0, dhash='', image_error='')
            folder = root / sid
            folder.mkdir(exist_ok=True)
            h = m.get('original.html')
            if h is not None and h.file_size <= MAX_MEMBER_BYTES:
                data = z.read(h)
                (folder / 'page.html').write_bytes(data)
                row.update(html_path=str(folder / 'page.html'), html_bytes=len(data),
                           has_password=int(bool(PW_RE.search(data))))
            shot = next((m[s] for s in SHOT_CHOICES if s in m and m[s].file_size <= MAX_MEMBER_BYTES), None)
            if shot is not None:
                try:
                    with Image.open(io.BytesIO(z.read(shot))) as im:
                        im.load()
                        row.update(orig_w=im.width, orig_h=im.height)
                        v = viewport_view(im)
                    std = float(np.asarray(v.convert('L'), dtype=np.float32).std())
                    v.save(folder / 'screenshot.jpg', quality=JPEG_QUALITY)
                    row.update(image_path=str(folder / 'screenshot.jpg'), image_ok=int(std >= 3.0),
                               gray_std=round(std, 2), dhash=dhash(v))
                except Exception as exc:
                    row['image_error'] = type(exc).__name__
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / '_parts' / f'{key}.csv', index=False)
    zpath.unlink()
    marker.touch()
    print(f'  xong {key}: {len(rows)} site, ảnh dùng được {sum(r["image_ok"] for r in rows)}')


zips = sorted(k for k in FILES if k.endswith('.zip'))
todo = ([(k, 1) for k in zips if k.startswith('phishing_')][:MAX_PHISHING_ZIPS]
        + [(k, 0) for k in zips if k.startswith('not-phishing_')][:MAX_BENIGN_ZIPS])
t_start = time.time()
for i, (key, label) in enumerate(todo, 1):
    print(f'[{i}/{len(todo)}] {time.time() - t_start:.0f}s')
    process_zip(key, label)

# 3) Manifest: các cột chính giống manifest PBL6 (sample_id, url, label, domain, html_path, image_path)
parts = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted((OUT / '_parts').glob('*.csv'))]
man = pd.concat(parts, ignore_index=True)
for c in ('label', 'orig_w', 'orig_h', 'image_ok', 'html_bytes', 'has_password'):
    man[c] = pd.to_numeric(man[c]).astype(int)
man['gray_std'] = pd.to_numeric(man['gray_std'])
man = man.merge(meta, on='sample_id', how='left')
no_meta = int(man.url.isna().sum())
man = man[man.url.notna() & man.url.ne('')].copy()
bad_label = int((man.label != man.label_csv).sum())
man['source_dataset'] = 'zenodo8041387'
man['url_len_ok'] = man.url.str.len().le(300).astype(int)
man['url_has_path'] = man.url.map(lambda u: int((urlsplit(u).path or '/') not in ('', '/')))
man['dup_count'] = man.groupby('dhash')['sample_id'].transform('size').where(man.dhash.ne(''), 0)
man.to_csv(MANIFEST, index=False)

# 4) Thống kê nhanh để quyết định dùng thế nào
print('\nmanifest:', MANIFEST, '| dòng:', len(man), '| site không có metadata:', no_meta, '| nhãn lệch CSV:', bad_label)
print(man.groupby('label').agg(n=('sample_id', 'size'), image_ok=('image_ok', 'sum'),
                               co_o_mat_khau=('has_password', 'mean'), url_co_path=('url_has_path', 'mean'),
                               url_qua_300=('url_len_ok', lambda s: int((s == 0).sum()))).round(3))
print('kích thước ảnh gốc:', man.groupby(['orig_w', 'orig_h']).size().sort_values(ascending=False).head(6).to_dict())
print('ngày quét:', man.scan_date.min(), '->', man.scan_date.max())
print('top domain hợp lệ:', man[man.label == 0].domain.value_counts().head(25).to_dict())
brands = man[man.label == 1].brands.map(lambda s: json.loads(s) if s.startswith('[') else []).explode().dropna()
print('top thương hiệu bị giả mạo:', brands.value_counts().head(25).to_dict())
dups = man[man.dup_count > 1]
print('ảnh trùng nhau (cùng dhash):', len(dups), 'mẫu trong', dups.dhash.nunique(), 'nhóm;',
      'trùng giữa hai nhãn:', int(dups.groupby('dhash').label.nunique().gt(1).sum()), 'nhóm')
print('dung lượng output:', round(sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e9, 2), 'GB')
