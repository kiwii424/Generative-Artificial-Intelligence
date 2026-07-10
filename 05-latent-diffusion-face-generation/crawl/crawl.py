"""Generic profile-page image crawler (Step 1).

Wide-collect, strict-filter design: grab every plausible <img> on each source
page (+ optionally follow person-profile links one level for full-size photos);
the downstream face QC (process.py align) is the real filter.

Politeness: robots.txt honored, >=1s/host gap, browser UA with contact note,
retry w/ backoff, on-disk cache (re-runs never re-download), manifest.jsonl.

Usage:
  python crawl.py --sources sources.yaml [--school batch1] [--dry_run]
"""

import argparse
import hashlib
import json
import re
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import urllib3
import yaml
from bs4 import BeautifulSoup

# many academic sites ship incomplete cert chains; we fall back per-host
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

ROOT = Path(__file__).parent
RAW = ROOT / "raw"
MANIFEST = ROOT / "manifest.jsonl"

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36 "
      "(academic-research-data-collection)")
HEADERS = {"User-Agent": UA, "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"}

SKIP_URL_PAT = re.compile(
    r"(logo|icon|banner|btn|button|qrcode|line_|fb_|facebook|youtube|instagram|"
    r"footer|header|bg[_\-./]|background|arrow|bullet|\.svg|\.gif)", re.I)
PERSON_LINK_PAT = re.compile(
    r"(people|faculty|member|teacher|staff|profile|師資|教師|人員|研究人員|"
    r"[?&]id=\d+|/p/406|/p/412)", re.I)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ""}

_last_hit = {}     # host -> ts
_robots = {}       # host -> RobotFileParser | None
_no_verify = set()  # hosts with broken cert chains


def polite_get(url, session, min_gap=1.0, timeout=15, retries=3):
    host = urlparse(url).netloc
    # robots.txt
    if host not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            rp.set_url(f"{urlparse(url).scheme}://{host}/robots.txt")
            rp.read()
            _robots[host] = rp
        except Exception:
            _robots[host] = None
    rp = _robots[host]
    if rp is not None:
        try:
            if not rp.can_fetch(UA, url):
                return None
        except Exception:
            pass
    # rate limit per host
    wait = _last_hit.get(host, 0) + min_gap - time.time()
    if wait > 0:
        time.sleep(wait)
    for attempt in range(retries):
        _last_hit[host] = time.time()
        try:
            r = session.get(url, headers=HEADERS, timeout=timeout,
                            verify=host not in _no_verify)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404, 410):
                return None
        except requests.exceptions.SSLError:
            _no_verify.add(host)   # broken chain -> retry without verification
            continue
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    return None


def extract_imgs(soup, base_url):
    urls = set()
    for img in soup.find_all("img"):
        for attr in ("src", "data-src", "data-original", "data-lazy-src"):
            v = img.get(attr)
            if not v:
                continue
            u = urljoin(base_url, v.strip())
            if urlparse(u).scheme not in ("http", "https"):
                continue
            if SKIP_URL_PAT.search(u):
                continue
            if Path(urlparse(u).path).suffix.lower() not in IMG_EXTS:
                continue
            urls.add(u)
        # srcset: take the last (largest) candidate
        if img.get("srcset"):
            cands = [s.strip().split()[0] for s in img["srcset"].split(",") if s.strip()]
            if cands:
                u = urljoin(base_url, cands[-1])
                if not SKIP_URL_PAT.search(u):
                    urls.add(u)
    return urls


def extract_person_links(soup, base_url, cap=300):
    host = urlparse(base_url).netloc
    links = []
    for a in soup.find_all("a", href=True):
        u = urljoin(base_url, a["href"].split("#")[0])
        if urlparse(u).netloc != host:
            continue
        if u == base_url:
            continue
        if PERSON_LINK_PAT.search(u):
            links.append(u)
    # dedupe, keep order
    seen, out = set(), []
    for u in links:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out[:cap]


def log_manifest(rec):
    with open(MANIFEST, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


_tombstones = None  # files logged in manifest but manually deleted -> never re-fetch


def load_tombstones():
    global _tombstones
    if _tombstones is None:
        _tombstones = set()
        snap = ROOT / "tombstones.txt"   # snapshot of manual deletions
        if snap.exists():
            _tombstones |= set(snap.read_text().splitlines())
        if MANIFEST.exists():
            for line in MANIFEST.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not (ROOT / rec["file"]).exists():
                    _tombstones.add(rec["img"])
        if _tombstones:
            print(f"[tombstones] {len(_tombstones)} manually-deleted images will be skipped")
    return _tombstones


def download(url, school, page_url, session, dry_run=False):
    if url in load_tombstones():
        return "tombstoned"
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    ext = Path(urlparse(url).path).suffix.lower() or ".jpg"
    dest = RAW / school / f"{h}{ext}"
    if dest.exists():
        return "cached"
    if dry_run:
        return "dry"
    r = polite_get(url, session)
    if r is None or not r.content:
        return "fail"
    ctype = r.headers.get("Content-Type", "")
    if "image" not in ctype and ext == ".jpg":
        return "not_image"
    if len(r.content) < 3000:   # tiny files are icons
        return "too_small"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    log_manifest({"school": school, "page": page_url, "img": url,
                  "file": str(dest.relative_to(ROOT)),
                  "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
    return "ok"


def crawl_page(url, school, session, depth=1, dry_run=False, stats=None):
    r = polite_get(url, session)
    if r is None:
        stats["page_fail"] += 1
        return
    soup = BeautifulSoup(r.text, "html.parser")
    stats["pages"] += 1
    for img_url in extract_imgs(soup, url):
        res = download(img_url, school, url, session, dry_run)
        stats[res] = stats.get(res, 0) + 1
    if depth > 0:
        for link in extract_person_links(soup, url):
            crawl_page(link, school, session, depth=depth - 1,
                       dry_run=dry_run, stats=stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ROOT / "sources.yaml"))
    ap.add_argument("--school", default=None, help="only crawl this school key")
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.sources).read_text())
    session = requests.Session()
    for school, entry in cfg.items():
        if args.school and school != args.school:
            continue
        pages = entry.get("pages", [])
        depth = entry.get("depth", args.depth)
        stats = {"pages": 0, "page_fail": 0}
        print(f"=== {school}: {len(pages)} source pages (depth={depth})")
        for page in pages:
            crawl_page(page, school, session, depth=depth,
                       dry_run=args.dry_run, stats=stats)
        n_files = len(list((RAW / school).glob("*"))) if (RAW / school).exists() else 0
        print(f"    {stats} -> {n_files} files in raw/{school}")


if __name__ == "__main__":
    main()
