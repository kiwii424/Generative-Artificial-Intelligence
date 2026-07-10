# PTT Stock Board Crawler and Article Analytics

A single-file command-line crawler that collects the 2025 posts from the *Stock* board of the PTT bulletin-board system (`https://www.ptt.cc/bbs/Stock`), plus a few analytics built on top of the crawled corpus. To find where 2025 begins and ends, I binary-search the board's paginated list index using the Unix timestamps embedded in article URLs. Article pages are fetched in parallel, and results go into an incremental, deduplicated cache so that follow-up queries don't re-crawl anything. Four subcommands (`crawl`, `push`, `popular`, `keyword`) drive the pipeline. Outputs are checked against a reference set with an intersection-over-union (IoU) matching script.

## Task

The tool must:

- **Crawl** every 2025 post of the PTT *Stock* board and emit two JSON Lines files: `articles.jsonl` (all articles) and `popular_articles.jsonl` (only "推爆" / heavily up-voted articles). Announcement posts (titles containing `[公告]`) and posts with missing/empty titles or unresolvable URLs are ignored; the list-page title is treated as authoritative.
- **Push statistics** (`push`): over a date range, report the total number of up-votes (推) and down-votes (噓) and the top-10 users by count for each.
- **Popular-article image extraction** (`popular`): over a date range, report the number of 推爆 articles and every image URL found in their bodies and comments.
- **Keyword-filtered image extraction** (`keyword`): over a date range, find articles whose body contains a keyword and collect every image URL in those articles.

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
- `keyword` (`0504`–`0831`, keyword `台股`): image-URL overlap ratio **0.99** (threshold 0.95).

The article counts come from line counts on the output files, and the overlap ratios are what `eval.py` reports.

## Usage

Install dependencies and crawl first, then run the query subcommands. All commands read and write files relative to the current working directory, and date arguments use the `MMDD` format.

```bash
pip install -r requirements.txt

# 1) Crawl all 2025 Stock-board articles -> articles.jsonl, popular_articles.jsonl
python main.py crawl

# 2) Push/boo statistics over a date range (start end, MMDD)
python main.py push 0304 0430          # -> push_0304_0430.json

# 3) Popular-article image URLs over a date range
python main.py popular 0401 0731       # -> popular_0401_0731.json

# 4) Keyword-filtered image URLs over a date range
python main.py keyword 0504 0831 台股  # -> keyword_0504_0831_台股.json
```

Validate produced outputs against the reference set:

```bash
python eval.py reference_outputs outputs
```

## Repository layout

```text
04-ptt-stock-crawler/
├── main.py                 # single-file CLI: crawl / push / popular / keyword
├── eval.py                 # IoU-style output validator
├── requirements.txt        # Python dependencies
├── reference_outputs/      # small reference set used by eval.py (tracked)
│   ├── articles.jsonl
│   ├── popular_articles.jsonl
│   ├── push_0304_0430.json
│   ├── popular_0401_0731.json
│   └── keyword_0504_0831_台股.json
└── outputs/                # crawl snapshot + query results (gitignored, regenerated)
```

Large or machine-specific artifacts are gitignored: `outputs/` (crawl snapshot), `.crawl_cache.jsonl` (article cache), `images/`, the virtual environment, and `__pycache__/`.

## Notes

When running large crawls, keep the per-request timeout and exponential backoff on HTTP 429 and server errors in place so the crawler waits instead of hammering the site on retries; the article cache also means a finished crawl doesn't get repeated. Please respect the source site's terms of service and apply reasonable rate limiting.
