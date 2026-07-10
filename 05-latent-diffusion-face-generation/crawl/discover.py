"""Semi-automatic profile-page discovery (Step 1a).

hub page (organization unit list / group list) -> department/group sites
-> links whose anchor text looks like a person directory -> sources.yaml.

Usage:
  python discover.py --hub https://example.org/units/list --school batch1
  python discover.py --homes homes.txt --school batch2
Then manually review/trim the generated sources_<school>.yaml.
"""

import argparse
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml
from bs4 import BeautifulSoup

from crawl import HEADERS, polite_get

ROOT = Path(__file__).parent

FACULTY_TEXT_PAT = re.compile(
    r"(師資|專任教師|專任師資|教師介紹|研究人員|本所人員|系所成員|"
    r"faculty|people|members|staff)", re.I)
# anchor texts to reject (administrative pages, emeritus often low-yield but fine)
REJECT_TEXT_PAT = re.compile(r"(行政|職員|招生|課程|法規|表單|下載|新聞|公告)", re.I)


def faculty_links_from_home(home_url, session):
    r = polite_get(home_url, session)
    if r is None:
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    host = urlparse(home_url).netloc
    out = []
    for a in soup.find_all("a", href=True):
        text = a.get_text(" ", strip=True)
        if not text or len(text) > 40:
            continue
        if not FACULTY_TEXT_PAT.search(text) or REJECT_TEXT_PAT.search(text):
            continue
        u = urljoin(home_url, a["href"].split("#")[0])
        if urlparse(u).netloc != host:
            continue
        out.append((u, text))
    # dedupe
    seen, dedup = set(), []
    for u, t in out:
        if u not in seen:
            seen.add(u)
            dedup.append((u, t))
    return dedup


def dept_homes_from_hub(hub_url, session, domain_filter=None):
    r = polite_get(hub_url, session)
    if r is None:
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    homes = set()
    for a in soup.find_all("a", href=True):
        u = urljoin(hub_url, a["href"].split("#")[0])
        netloc = urlparse(u).netloc
        if not netloc or urlparse(u).scheme not in ("http", "https"):
            continue
        if domain_filter and domain_filter not in netloc:
            continue
        # keep site roots / shallow paths only
        if len(urlparse(u).path.strip("/").split("/")) <= 2:
            homes.add(f"{urlparse(u).scheme}://{netloc}/")
    return sorted(homes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--school", required=True)
    ap.add_argument("--hub", default=None, help="organization unit-list page")
    ap.add_argument("--homes", default=None, help="txt file: one dept/institute home URL per line")
    ap.add_argument("--domain_filter", default=None,
                    help="only keep dept domains containing this substring")
    args = ap.parse_args()

    session = requests.Session()
    if args.hub:
        homes = dept_homes_from_hub(args.hub, session, args.domain_filter)
    else:
        homes = [l.strip() for l in Path(args.homes).read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    print(f"{len(homes)} candidate dept/institute homes")

    pages = []
    for home in homes:
        links = faculty_links_from_home(home, session)
        for u, t in links[:3]:    # top 3 profile-ish links per site
            print(f"  {home}  ->  [{t}] {u}")
            pages.append(u)

    out = ROOT / f"sources_{args.school}.yaml"
    out.write_text(yaml.safe_dump({args.school: {"pages": sorted(set(pages)), "depth": 1}},
                                  allow_unicode=True))
    print(f"\n{len(set(pages))} profile pages -> {out}  (review & merge into sources.yaml)")


if __name__ == "__main__":
    main()
