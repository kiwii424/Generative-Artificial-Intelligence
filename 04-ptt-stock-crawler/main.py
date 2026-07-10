#!/usr/bin/env python3
from __future__ import annotations

import datetime
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from typing import Optional
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup


# Constants
BASE = "https://www.ptt.cc"
BOARD = "/bbs/Stock"
TZ = ZoneInfo("Asia/Taipei")
YEAR_START_TS = 1735660800  # 2025-01-01 00:00 Asia/Taipei
YEAR_END_TS = 1767196800    # 2026-01-01 00:00 Asia/Taipei

IMG_RE = re.compile(
    r'https?://\S+?\.(?:jpe?g|png|gif)(?![A-Za-z0-9])',
    re.IGNORECASE,
)
URL_TS_RE = re.compile(r"/M\.(\d+)\.A\.")
INDEX_NUM_RE = re.compile(r"index(\d+)\.html")

ARTICLES_PATH = "articles.jsonl"
POPULAR_PATH = "popular_articles.jsonl"
CACHE_PATH = ".crawl_cache.jsonl"

NUM_WORKERS = max(2, min(os.cpu_count() or 4, 8))
HTTP_TIMEOUT = 20
HTTP_RETRIES = 3
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) PTTCrawler/1.0"


# HTTP layer (per-worker Session via multiprocessing initializer)
_SESSION: Optional[requests.Session] = None


def _init_worker() -> None:
    global _SESSION
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    s.cookies.update({"over18": "1"})
    _SESSION = s


def _get_session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _init_worker()
    assert _SESSION is not None
    return _SESSION


def fetch(url: str) -> Optional[str]:
    sess = _get_session()
    for attempt in range(HTTP_RETRIES):
        try:
            r = sess.get(url, timeout=HTTP_TIMEOUT)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return None
        except requests.exceptions.RequestException:
            time.sleep(2 ** attempt)
    return None


# Date helpers
def ts_to_mmdd(ts: int) -> str:
    return datetime.datetime.fromtimestamp(ts, TZ).strftime("%m%d")


# Listing layer
def _list_url(idx) -> str:
    if idx == "latest":
        return f"{BASE}{BOARD}/index.html"
    return f"{BASE}{BOARD}/index{idx}.html"


def parse_list_page(html: str) -> list[dict]:
    """Return list items with raw metadata; caller applies further filters."""
    soup = BeautifulSoup(html, "lxml")
    items: list[dict] = []
    for ent in soup.select("div.r-ent"):
        title_div = ent.select_one("div.title")
        if title_div is None:
            continue
        a = title_div.select_one("a")
        if a is None:
            continue
        title = a.get_text(strip=True)
        if not title:
            continue
        href = a.get("href") or ""
        if not href:
            continue
        m = URL_TS_RE.search(href)
        if not m:
            continue
        ts = int(m.group(1))
        nrec_div = ent.select_one("div.nrec")
        is_popular = (
            nrec_div is not None and nrec_div.get_text(strip=True) == "爆"
        )
        url = BASE + href if href.startswith("/") else href
        items.append(
            {
                "ts": ts,
                "date": ts_to_mmdd(ts),
                "title": title,
                "url": url,
                "is_popular": is_popular,
            }
        )
    return items


def get_latest_page_index() -> int:
    html = fetch(_list_url("latest"))
    if html is None:
        raise RuntimeError("Cannot fetch latest list page")
    soup = BeautifulSoup(html, "lxml")
    for a in soup.select(".btn-group-paging a"):
        if "上頁" in a.get_text():
            m = INDEX_NUM_RE.search(a.get("href") or "")
            if m:
                return int(m.group(1)) + 1
    return 1


def _page_ts_range(idx) -> Optional[tuple[int, int]]:
    html = fetch(_list_url(idx))
    if html is None:
        return None
    items = parse_list_page(html)
    if not items:
        return None
    tss = [it["ts"] for it in items]
    return min(tss), max(tss)


def find_2025_page_range(latest: int) -> tuple[int, int]:
    """Returns (start_page, end_page_inclusive) covering all 2025 articles."""
    # Lower bound: smallest N such that max(ts on page N) >= YEAR_START_TS
    lo, hi = 1, latest
    while lo < hi:
        mid = (lo + hi) // 2
        rng = _page_ts_range(mid)
        if rng is None or rng[1] < YEAR_START_TS:
            lo = mid + 1
        else:
            hi = mid
    start_page = max(1, lo - 1)  # widen by 1 to capture border articles

    # Upper bound: smallest N such that min(ts on page N) >= YEAR_END_TS
    lo, hi = start_page, latest
    while lo < hi:
        mid = (lo + hi) // 2
        rng = _page_ts_range(mid)
        if rng is None or rng[0] < YEAR_END_TS:
            lo = mid + 1
        else:
            hi = mid
    end_page = min(latest, lo)  # already overshoots into 2026; safe for border
    return start_page, end_page


# Article parser
def parse_article(html: str) -> Optional[dict]:
    soup = BeautifulSoup(html, "lxml")
    main = soup.select_one("#main-content")
    if main is None:
        return None

    pushes: list[dict] = []
    for p in main.select("div.push"):
        tag_el = p.select_one(".push-tag")
        uid_el = p.select_one(".push-userid")
        if tag_el is None or uid_el is None:
            continue
        pushes.append(
            {
                "tag": tag_el.get_text().strip(),
                "user_id": uid_el.get_text(),  # keep PTT 12-wide padding
            }
        )

    main_text = main.get_text()
    sender_idx = main_text.find("※ 發信站")
    if sender_idx != -1:
        author_idx = main_text.find("作者")
        start_idx = author_idx if 0 <= author_idx < sender_idx else 0
        body_for_keyword = main_text[start_idx:sender_idx]
    else:
        body_for_keyword = None


    image_urls = IMG_RE.findall(str(main))


    return {
        "body_for_keyword": body_for_keyword,
        "image_urls": image_urls,
        "pushes": pushes,
    }


# Worker entrypoints (must be top-level for multiprocessing pickling)
def _worker_fetch_list(idx) -> list[dict]:
    html = fetch(_list_url(idx))
    if html is None:
        return []
    return parse_list_page(html)


def _worker_fetch_article(url: str) -> dict:
    html = fetch(url)
    if html is None:
        return {"url": url, "data": None}
    parsed = parse_article(html)
    return {"url": url, "data": parsed}


def fetch_many_articles(urls: list[str]) -> dict[str, Optional[dict]]:
    if not urls:
        return {}
    out: dict[str, Optional[dict]] = {}
    with mp.Pool(NUM_WORKERS, initializer=_init_worker) as pool:
        for r in pool.imap_unordered(_worker_fetch_article, urls, chunksize=25):
            out[r["url"]] = r["data"]
    return out


# Cache and file IO
def load_cache() -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not os.path.exists(CACHE_PATH):
        return cache
    with open(CACHE_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = rec.get("url")
            if not url:
                continue
            cache[url] = rec  # last-wins on duplicates
    return cache


def load_articles(path: str) -> list[dict]:
    items: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def write_atomic_jsonl(path: str, items: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(
                json.dumps(
                    {
                        "date": it["date"],
                        "title": it["title"].strip(),
                        "url": it["url"].strip(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    os.replace(tmp, path)


# Commands
def cmd_crawl() -> None:
    sys.stderr.write("[crawl] discovering 2025 page range...\n")
    sys.stderr.flush()
    _init_worker()
    latest = get_latest_page_index()
    start_page, end_page = find_2025_page_range(latest)
    sys.stderr.write(
        f"[crawl] pages [{start_page}, {end_page}] of latest={latest}\n"
    )
    sys.stderr.flush()

    pages = list(range(start_page, end_page + 1))
    items_by_url: dict[str, dict] = {}
    with mp.Pool(NUM_WORKERS, initializer=_init_worker) as pool:
        done_pages = 0
        for page_items in pool.imap_unordered(
            _worker_fetch_list, pages, chunksize=4
        ):
            for it in page_items:
                if not (YEAR_START_TS <= it["ts"] < YEAR_END_TS):
                    continue
                if "[公告]" in it["title"]:
                    continue
                prev = items_by_url.get(it["url"])
                if prev is None:
                    items_by_url[it["url"]] = it
                else:
                    prev["is_popular"] = prev["is_popular"] or it["is_popular"]
            done_pages += 1
            if done_pages % 100 == 0:
                sys.stderr.write(
                    f"[crawl] list pages {done_pages}/{len(pages)} "
                    f"({len(items_by_url)} articles)\n"
                )
                sys.stderr.flush()
    sys.stderr.write(
        f"[crawl] {len(items_by_url)} 2025 articles after list-page scan\n"
    )
    sys.stderr.flush()

    cache_existing = load_cache()
    done_urls = {
        u
        for u, rec in cache_existing.items()
        if not rec.get("fetch_failed")
        and "pushes" in rec
        and "image_urls" in rec
    }
    todo = [u for u in items_by_url if u not in done_urls]
    sys.stderr.write(
        f"[crawl] fetching {len(todo)} articles "
        f"({len(items_by_url) - len(todo)} cached)\n"
    )
    sys.stderr.flush()

    if todo:
        with open(CACHE_PATH, "a", encoding="utf-8") as fp:
            count = 0
            failed_urls: list[str] = []
            with mp.Pool(NUM_WORKERS, initializer=_init_worker) as pool:
                for result in pool.imap_unordered(
                    _worker_fetch_article, todo, chunksize=25
                ):
                    url = result["url"]
                    data = result["data"]
                    meta = items_by_url.get(url, {})
                    rec = {
                        "url": url,
                        "date": meta.get("date", ""),
                        "title": meta.get("title", "").strip(),
                        "is_popular": meta.get("is_popular", False),
                    }
                    if data is None:
                        rec["fetch_failed"] = True
                        rec["body_for_keyword"] = None
                        rec["image_urls"] = []
                        rec["pushes"] = []
                        failed_urls.append(url)
                    else:
                        rec["body_for_keyword"] = data["body_for_keyword"]
                        rec["image_urls"] = data["image_urls"]
                        rec["pushes"] = data["pushes"]
                        rec["fetch_failed"] = False
                    fp.write(
                        json.dumps(rec, ensure_ascii=False) + "\n"
                    )
                    fp.flush()
                    count += 1
                    if count % 500 == 0:
                        sys.stderr.write(
                            f"[crawl] fetched {count}/{len(todo)}\n"
                        )
                        sys.stderr.flush()

            if failed_urls:
                sys.stderr.write(
                    f"[crawl] retrying {len(failed_urls)} failed urls...\n"
                )
                sys.stderr.flush()
                with mp.Pool(NUM_WORKERS, initializer=_init_worker) as pool:
                    for result in pool.imap_unordered(
                        _worker_fetch_article, failed_urls, chunksize=10
                    ):
                        url = result["url"]
                        data = result["data"]
                        meta = items_by_url.get(url, {})
                        if data is None:
                            continue
                        rec = {
                            "url": url,
                            "date": meta.get("date", ""),
                            "title": meta.get("title", "").strip(),
                            "is_popular": meta.get("is_popular", False),
                            "body_for_keyword": data["body_for_keyword"],
                            "image_urls": data["image_urls"],
                            "pushes": data["pushes"],
                            "fetch_failed": False,
                        }
                        fp.write(
                            json.dumps(rec, ensure_ascii=False) + "\n"
                        )
                        fp.flush()

    final_items = list(items_by_url.values())
    write_atomic_jsonl(ARTICLES_PATH, final_items)
    popular_items = [it for it in final_items if it.get("is_popular")]
    write_atomic_jsonl(POPULAR_PATH, popular_items)
    sys.stderr.write(
        f"[crawl] wrote {len(final_items)} articles, "
        f"{len(popular_items)} popular\n"
    )
    sys.stderr.flush()


def _hydrate(cache: dict[str, dict], urls: list[str]) -> None:
    missing = [
        u
        for u in urls
        if u not in cache
        or cache[u].get("fetch_failed")
        or "pushes" not in cache[u]
        or "image_urls" not in cache[u]
    ]
    if not missing:
        return
    sys.stderr.write(f"[hydrate] cache miss for {len(missing)} urls\n")
    sys.stderr.flush()
    fetched = fetch_many_articles(missing)
    new_records: list[dict] = []
    for u, data in fetched.items():
        if data is None:
            continue
        rec = cache.get(u, {"url": u})
        rec.update(data)
        rec["fetch_failed"] = False
        rec["url"] = u
        cache[u] = rec
        new_records.append(rec)
    if new_records:
        with open(CACHE_PATH, "a", encoding="utf-8") as fp:
            for rec in new_records:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fp.flush()


def cmd_push(start_date: str, end_date: str) -> None:
    articles = load_articles(ARTICLES_PATH)
    in_range = [
        a for a in articles if start_date <= a["date"] <= end_date
    ]
    cache = load_cache()
    _hydrate(cache, [a["url"] for a in in_range])

    push_c: Counter = Counter()
    boo_c: Counter = Counter()
    for a in in_range:
        rec = cache.get(a["url"])
        if rec is None:
            continue
        for p in rec.get("pushes", []):
            tag = p.get("tag", "")
            uid = p.get("user_id", "")
            if tag == "推":
                push_c[uid] += 1
            elif tag == "噓":
                boo_c[uid] += 1

    def top10(c: Counter) -> list[dict]:
        items = sorted(c.items(), key=lambda x: (-x[1], x[0]))[:10]
        return [{"user_id": uid, "count": cnt} for uid, cnt in items]

    out = {
        "push": {"total": sum(push_c.values()), "top10": top10(push_c)},
        "boo": {"total": sum(boo_c.values()), "top10": top10(boo_c)},
    }
    fname = f"push_{start_date}_{end_date}.json"
    write_push_json(fname, out)


def write_push_json(path: str, out: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n")
        for section_idx, section_name in enumerate(("push", "boo")):
            section = out[section_name]
            section_comma = "," if section_idx == 0 else ""
            f.write(f'  "{section_name}": {{\n')
            f.write(f'    "total": {json.dumps(section["total"])},\n')
            f.write('    "top10": [\n')
            for item_idx, item in enumerate(section["top10"]):
                item_comma = "," if item_idx + 1 < len(section["top10"]) else ""
                user_id = json.dumps(item["user_id"], ensure_ascii=False)
                count = json.dumps(item["count"])
                f.write(
                    f'      {{"user_id": {user_id}, "count": {count}}}'
                    f"{item_comma}\n"
                )
            f.write("    ]\n")
            f.write(f"  }}{section_comma}\n")
        f.write("}\n")


def cmd_popular(start_date: str, end_date: str) -> None:
    pop_articles = load_articles(POPULAR_PATH)
    in_range = [
        a for a in pop_articles if start_date <= a["date"] <= end_date
    ]
    cache = load_cache()
    _hydrate(cache, [a["url"] for a in in_range])

    imgs: list[str] = []
    for a in in_range:
        rec = cache.get(a["url"])
        if rec is None:
            continue
        imgs.extend(rec.get("image_urls", []))

    out = {
        "number_of_popular_articles": len(in_range),
        "image_urls": imgs,
    }
    fname = f"popular_{start_date}_{end_date}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def cmd_keyword(start_date: str, end_date: str, keyword: str) -> None:
    articles = load_articles(ARTICLES_PATH)
    in_range = [
        a for a in articles if start_date <= a["date"] <= end_date
    ]
    cache = load_cache()
    _hydrate(cache, [a["url"] for a in in_range])

    imgs: list[str] = []
    for a in in_range:
        rec = cache.get(a["url"])
        if rec is None:
            continue
        body = rec.get("body_for_keyword")
        if not body:
            continue  # no ※ 發信站 separator, skip entirely
        if keyword not in body:
            continue
        imgs.extend(rec.get("image_urls", []))

    out = {"image_urls": imgs}
    fname = f"keyword_{start_date}_{end_date}_{keyword}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


# Entry
def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.stderr.write(
            "usage: python main.py {crawl|push|popular|keyword} ...\n"
        )
        return 1
    cmd = argv[1]
    args = argv[2:]
    if cmd == "crawl":
        cmd_crawl()
    elif cmd == "push" and len(args) == 2:
        cmd_push(args[0], args[1])
    elif cmd == "popular" and len(args) == 2:
        cmd_popular(args[0], args[1])
    elif cmd == "keyword" and len(args) == 3:
        cmd_keyword(args[0], args[1], args[2])
    else:
        sys.stderr.write(f"unknown or malformed command: {cmd} {args}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
