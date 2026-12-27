# PTT Stock board crawler and article analytics

A single-file crawler for every 2025 post on the *Stock* board of PTT (`https://www.ptt.cc/bbs/Stock`), with three query subcommands on top of the crawled corpus. It collected **28,558** posts, and its article set matches the reference set with overlap **1.00**.

## Task

The tool must:

- Crawl every 2025 post of the PTT *Stock* board and emit two JSON Lines files: `articles.jsonl` (all articles) and `popular_articles.jsonl` (only "推爆" / heavily up-voted articles). Announcement posts (titles containing `[公告]`) and posts with missing/empty titles or unresolvable URLs are ignored; the list-page title is treated as authoritative.
- Push statistics (`push`): over a date range, report the total number of up-votes (推) and down-votes (噓) and the top-10 users by count for each.
- Popular-article image extraction (`popular`): over a date range, report the number of 推爆 articles and every image URL found in their bodies and comments.
- Keyword-filtered image extraction (`keyword`): over a date range, find articles whose body contains a keyword and collect every image URL in those articles.

Everything runs from a single-file CLI (`main.py`) with the four subcommands above.

## Method

`find_2025_page_range` runs two binary searches over the board's `index{n}.html` pages. Each page's timestamp range comes from the Unix timestamps embedded in article URLs (`/M.<ts>.A.`), so the 2025 lower and upper page boundaries fall out in `O(log N)` page fetches rather than a full scan of the board. The 2025 window is defined in the `Asia/Taipei` time zone, and both boundary pages are widened by one so that cross-year border articles aren't dropped.

The HTTP layer gives each worker a `requests.Session` configured with the `over18=1` cookie, a fixed `User-Agent`, a request timeout, and up to three retries with exponential backoff (`2 ** attempt`) on transient status codes (429, 500, 502, 503, 504) and connection errors.

List pages and article pages are parsed with BeautifulSoup on the `lxml` backend. List parsing pulls out `date`, `title`, `url`, and an `is_popular` flag (the list-page vote cell showing "爆"). Article parsing pulls comment push/boo tags and user IDs, image URLs, and the keyword-searchable body segment (from the author line up to the "※ 發信站" separator).

Both list-page discovery and article fetching run through `multiprocessing.Pool`, with the HTTP session created per worker via a pool initializer.

Article page results are appended to a JSON Lines cache (`.crawl_cache.jsonl`) keyed by URL, with last-write-wins deduplication. Re-runs skip already-fetched articles, and the `push`/`popular`/`keyword` subcommands hydrate only cache misses.

`crawl` writes `articles.jsonl` and `popular_articles.jsonl` atomically (write-to-temp then `os.replace`). The query subcommands read those derived files plus the cache, so they never touch the network unless a needed article is missing.

For evaluation, `eval.py` compares produced outputs against `reference_outputs/` using IoU-style matching: a set IoU over `(date, title, url)` tuples for the crawl files, an IoU over ordered user-ID pairs for `push`, and an IoU over image URL sets for `popular` and `keyword`, each gated by a threshold.

## Results

Local crawl snapshot (in the gitignored `outputs/` directory):

| Output                                   | Count  |
| ---------------------------------------- | ------ |
| `articles.jsonl` (all 2025 articles)     | 28,558 |
| `popular_articles.jsonl` (推爆 articles) | 60     |

Validation of that snapshot against `reference_outputs/` via `eval.py`:

- `crawl`: article-set and popular-article-set overlap ratio **1.00** (threshold 0.95).
- `keyword` (`0504` to `0831`, keyword `台股`): image-URL overlap ratio **0.99** (threshold 0.95).

The article counts come from line counts on the output files, and the overlap ratios are what `eval.py` reports.

## How to run

`pip install -r requirements.txt && python main.py crawl && python eval.py reference_outputs outputs`. The query subcommands take `MMDD` dates, for example `python main.py push 0304 0430` or `python main.py keyword 0504 0831 台股`.

## What I wrote vs what was provided

`main.py` is mine. The task definition and `reference_outputs/` came with the task. The crawl snapshot (`outputs/`) and the article cache (`.crawl_cache.jsonl`) are not in git. The retry backoff on HTTP 429 and server errors keeps re-runs from hammering the site.
