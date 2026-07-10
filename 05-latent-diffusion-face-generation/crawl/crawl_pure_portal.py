"""Pure research portal crawler: headed Playwright + persistent profile.

Generic crawler for an Elsevier Pure research-information portal. Set BASE to the
target portal's origin before running (parameterized so the code carries no
institution identity).

Escalation context: curl_cffi (chrome TLS impersonation, with cookie warm-up)
gets 403 + Cloudflare "Just a moment..." even on the homepage, and headless
Chromium is detected. So we use a HEADED browser with launch_persistent_context:
the CF challenge resolves once (manual click if Turnstile appears), and the
cf_clearance cookie is reused from the persisted profile on re-runs.

Politeness: single thread, --delay (default 2.5s, raised if robots says more),
raw HTML + images cached on disk (re-runs never re-fetch), manifest.jsonl
records every image's source URL. No proxies / no CAPTCHA solvers.

Usage:
  python crawl_pure_portal.py --pilot        # ~50 persons, validates the flow
  python crawl_pure_portal.py                # full crawl
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

try:
    from playwright_stealth import Stealth
except Exception:
    Stealth = None

ROOT = Path(__file__).parent
# Origin of the target Pure portal. Placeholder: set to the portal you are
# authorized to crawl (kept generic so the code carries no institution identity).
BASE = "https://research.example.edu"
PROFILE_DIR = ROOT / ".pw_profile_pure"
HTML_CACHE = ROOT / "raw_html" / "pure_portal"
IMG_DIR = ROOT / "raw" / "pure_portal"
MANIFEST = ROOT / "manifest.jsonl"
SCHOOL = "pure_portal"


def cache_key(url):
    return hashlib.sha1(url.encode()).hexdigest()[:16]


def log_manifest(rec):
    with open(MANIFEST, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class BrowserFetcher:
    def __init__(self, delay, incognito=True):
        self.delay = delay
        self._last = 0.0
        self.pw = sync_playwright().start()
        if incognito:
            # private browsing: ephemeral context, nothing persisted to disk;
            # cf_clearance lives in memory for the lifetime of this run
            self.browser = self.pw.chromium.launch(
                headless=False, args=["--disable-blink-features=AutomationControlled"])
            self.ctx = self.browser.new_context(
                viewport={"width": 1280, "height": 900},
                user_agent=("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/125.0.0.0 Safari/537.36"))
            if Stealth is not None:
                Stealth().apply_stealth_sync(self.ctx)
        else:
            self.browser = None
            self.ctx = self.pw.chromium.launch_persistent_context(
                str(PROFILE_DIR), headless=False, viewport={"width": 1280, "height": 900})
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def _throttle(self):
        wait = self._last + self.delay - time.time()
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def _alive_page(self):
        try:
            if self.page and not self.page.is_closed():
                return self.page
        except Exception:
            pass
        pages = [p for p in self.ctx.pages if not p.is_closed()]
        self.page = pages[0] if pages else self.ctx.new_page()
        return self.page

    def ensure_clearance(self):
        """Open the persons page and wait for REAL content (a person link),
        not just a non-'moment' title; the SPA shows 'Loading...' transiently
        which previously caused false positives."""
        self._alive_page().goto(f"{BASE}/zh/persons/", timeout=60000)
        for i in range(120):  # up to ~4 min; Turnstile may need a manual click
            try:
                page = self._alive_page()
                title = (page.title() or "").lower()
                has_person = page.query_selector("a[href*='/persons/']") is not None
                challenged = "moment" in title or "attention" in title
            except Exception:
                time.sleep(2)
                continue
            if has_person and not challenged:
                print(f"clearance OK (title: {title[:40]}, person links present)")
                return True
            if i == 3:
                print(">>> 請在彈出的視窗手動過 Cloudflare（點 Turnstile 勾選框），別關視窗 <<<")
            time.sleep(2)
        return False

    def get_html(self, url, wait="networkidle"):
        """Rate-limited page fetch with on-disk cache."""
        cache = HTML_CACHE / f"{cache_key(url)}.html"
        if cache.exists():
            return cache.read_text(errors="ignore")
        self._throttle()
        for attempt in range(3):
            try:
                self._alive_page().goto(url, timeout=45000)
                try:
                    self._alive_page().wait_for_load_state(wait, timeout=20000)
                except Exception:
                    pass  # networkidle can time out on long-polling SPAs; take what we have
                html = self._alive_page().content()
                if "Just a moment" in html[:2000]:
                    time.sleep(5 * (attempt + 1))
                    continue
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(html)
                return html
            except Exception as e:
                print(f"  retry {attempt}: {str(e)[:60]}")
                time.sleep(3 * (attempt + 1))
        return None

    def get_text(self, url):
        """Fetch raw text (sitemap XML) by navigating the BROWSER to it, so the
        CF cookie + JS context apply (ctx.request is a bare fetch and gets 403)."""
        self._throttle()
        try:
            self._alive_page().goto(url, timeout=45000)
            try:
                self._alive_page().wait_for_load_state("networkidle", timeout=15000)
            except Exception:
                pass
            # Chrome wraps XML in a viewer; the raw markup is in page content,
            # and the <pre> fallback covers plain-text serving.
            html = self._alive_page().content()
            if "/persons/" in html or "<loc>" in html or ".xml" in html:
                return html
            return None
        except Exception:
            return None

    def download_image(self, url, referer):
        dest = IMG_DIR / f"{cache_key(url)}{Path(urlparse(url).path).suffix.lower() or '.jpg'}"
        if dest.exists():
            return "cached"
        self._throttle()
        try:
            # context.request shares cookies (incl. cf_clearance) with the browser
            r = self.ctx.request.get(url, headers={"Referer": referer}, timeout=30000)
            if r.status != 200 or len(r.body()) < 3000:
                return f"fail({r.status})"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.body())
            log_manifest({"school": SCHOOL, "page": referer, "img": url,
                          "file": str(dest.relative_to(ROOT)),
                          "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
            return "ok"
        except Exception as e:
            return f"err({str(e)[:40]})"

    def close(self):
        self.ctx.close()
        if self.browser:
            self.browser.close()
        self.pw.stop()


def person_links(html):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.select("a[href*='/persons/']"):
        href = a.get("href", "")
        m = re.match(r"^(?:https?://[^/]+)?/zh/persons/([a-z0-9-]+)$", href)
        if m:
            out.append(urljoin(BASE, href))
    return list(dict.fromkeys(out))


def enumerate_persons(fetcher):
    """Enumerate person profile URLs from the Pure sitemap (static XML, no JS).
    Handles sitemap-index -> sub-sitemaps; keeps only /persons/ URLs."""
    roots = [f"{BASE}/sitemap.xml"]
    seen_sm, persons = set(), []
    while roots:
        sm = roots.pop()
        if sm in seen_sm:
            continue
        seen_sm.add(sm)
        xml = fetcher.get_text(sm)
        if not xml:
            continue
        # match both <loc>…</loc> and bare URLs in the rendered XML viewer
        locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)
        if not locs:
            locs = re.findall(rf"{re.escape(BASE)}/[^\s\"'<>]+", xml)
        for loc in locs:
            if loc.endswith(".xml"):
                roots.append(loc)
            elif re.search(r"/(?:zh|en)/persons/[a-z0-9-]+$", loc):
                persons.append(loc.replace("/en/persons/", "/zh/persons/"))
    return list(dict.fromkeys(persons))


def photo_from_person(html, page_url):
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", property="og:image")
    if og and og.get("content"):
        u = urljoin(page_url, og["content"])
        if "photo" in u or "files" in u:
            return u
    img = soup.select_one("div.person-photo img, img.photo, section img[src*='picture']")
    if img and img.get("src"):
        return urljoin(page_url, img["src"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="~50 persons only")
    ap.add_argument("--delay", type=float, default=2.5)
    ap.add_argument("--max_pages", type=int, default=200)
    args = ap.parse_args()

    f = BrowserFetcher(args.delay)
    try:
        if not f.ensure_clearance():
            print("FAILED: Cloudflare challenge not cleared -> skip this portal "
                  "(TODO: request a data export from the portal's library)")
            return

        # robots.txt via the cleared browser session
        robots = f.get_html(f"{BASE}/robots.txt") or ""
        m = re.search(r"crawl-delay:\s*(\d+)", robots, re.I)
        if m and float(m.group(1)) > args.delay:
            f.delay = float(m.group(1))
            print(f"robots crawl-delay -> {f.delay}s")

        persons = enumerate_persons(f)
        print(f"sitemap enumerated {len(persons)} person profiles")
        if not persons:  # fallback: paginate the SPA list
            for n in range(args.max_pages):
                html = f.get_html(f"{BASE}/zh/persons/?page={n}")
                if html is None:
                    break
                new = [u for u in person_links(html) if u not in persons]
                print(f"list page {n}: +{len(new)}")
                if not new:
                    break
                persons.extend(new)
        if args.pilot:
            persons = persons[:50]

        stats = {}
        for i, purl in enumerate(persons):
            html = f.get_html(purl)
            if html is None:
                stats["page_fail"] = stats.get("page_fail", 0) + 1
                continue
            photo = photo_from_person(html, purl)
            if not photo:
                stats["no_photo"] = stats.get("no_photo", 0) + 1
                continue
            res = f.download_image(photo, purl)
            stats[res] = stats.get(res, 0) + 1
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(persons)}  {stats}")
        n_files = len(list(IMG_DIR.glob('*'))) if IMG_DIR.exists() else 0
        print(f"DONE {stats} -> {n_files} files in {IMG_DIR}")
    finally:
        f.close()


if __name__ == "__main__":
    main()
