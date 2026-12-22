"""Draw the per-project pipeline diagrams as plain SVG.

Each diagram follows the code in its project folder (file names are noted next to
each spec below). Boxes: blue = step implemented in the project code (third-party
models it calls are named inside the box), dashed gray = frozen pretrained model
that is a stage of its own, plain gray = data in or out.

Run from the repo root:
    python3 docs/make_diagrams.py
"""

from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
LINE = "#8c8c8c"
DATA_STROKE = "#b3b3b3"
ACCENT = "#257de0"
ACCENT_FILL = "#f1f6fd"

TITLE_PX = 13
DETAIL_PX = 11.5
TITLE_CW = 7.5   # approx. width of one bold character at TITLE_PX
DETAIL_CW = 6.4  # approx. width of one regular character at DETAIL_PX
PAD_X = 12
GAP_X = 30
ROW_GAP = 46
MARGIN = 20


class Box:
    def __init__(self, key, title, details=(), kind="step"):
        self.key = key
        self.title = title
        self.details = list(details)
        self.kind = kind  # step | frozen | data
        self.w = max([len(title) * TITLE_CW] + [len(d) * DETAIL_CW for d in self.details]) + 2 * PAD_X
        self.h = 16 + TITLE_PX + len(self.details) * (DETAIL_PX + 4) + 6
        self.x = self.y = 0

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


def layout(rows):
    """rows: list of lists of Box. Rows are left-aligned and stacked."""
    y = MARGIN
    for row in rows:
        x = MARGIN
        row_h = max(b.h for b in row)
        for b in row:
            b.x, b.y = x, y + (row_h - b.h) / 2
            b.row_bottom = y + row_h
            x += b.w + GAP_X
        y += row_h + ROW_GAP
    width = max(b.x + b.w for row in rows for b in row) + MARGIN
    height = y - ROW_GAP + MARGIN
    return width, height


def box_svg(b):
    out = []
    if b.kind == "step":
        stroke, fill, dash = ACCENT, ACCENT_FILL, ""
    elif b.kind == "frozen":
        stroke, fill, dash = LINE, SURFACE, ' stroke-dasharray="4 3"'
    else:
        stroke, fill, dash = DATA_STROKE, SURFACE, ""
    out.append(
        f'<rect x="{b.x:.1f}" y="{b.y:.1f}" width="{b.w:.1f}" height="{b.h:.1f}" rx="6" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"{dash}/>'
    )
    ty = b.y + 10 + TITLE_PX
    out.append(
        f'<text x="{b.x + PAD_X:.1f}" y="{ty:.1f}" font-size="{TITLE_PX}" font-weight="600" '
        f'fill="{TEXT}">{escape(b.title)}</text>'
    )
    for i, d in enumerate(b.details):
        dy = ty + (i + 1) * (DETAIL_PX + 4)
        out.append(
            f'<text x="{b.x + PAD_X:.1f}" y="{dy:.1f}" font-size="{DETAIL_PX}" '
            f'fill="{TEXT_2}">{escape(d)}</text>'
        )
    return out


def path_svg(points):
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return (f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.3" '
            f'marker-end="url(#arrow)"/>')


def right(a, b):
    """a's right edge to b's left edge, with a vertical jog if they sit at different heights."""
    x0, y0, x1, y1 = a.x + a.w, a.cy, b.x - 2, b.cy
    if abs(y0 - y1) < 1:
        return [(x0, y0), (x1, y1)]
    xm = (x0 + x1) / 2
    return [(x0, y0), (xm, y0), (xm, y1), (x1, y1)]


def down(a, b, ax=None, bx=None):
    """a's bottom to b's top, elbow through the gap between rows."""
    x0 = a.cx if ax is None else a.x + ax * a.w
    x1 = b.cx if bx is None else b.x + bx * b.w
    y0, y1 = a.y + a.h, b.y - 2
    ym = a.row_bottom + ROW_GAP / 2
    if abs(x0 - x1) < 1:
        return [(x0, y0), (x1, y1)]
    return [(x0, y0), (x0, ym), (x1, ym), (x1, y1)]


def up(a, b):
    """a's top to b's bottom."""
    x0, y0, x1, y1 = a.cx, a.y, b.cx, b.y + b.h + 2
    ym = (y0 + y1) / 2
    return [(x0, y0), (x0, ym), (x1, ym), (x1, y1)]


def legend(y, kinds):
    labels = {
        "step": "implemented in this project",
        "frozen": "frozen pretrained model",
        "data": "data in / out",
    }
    out, x = [], MARGIN
    for k in kinds:
        if k == "step":
            attrs = f'fill="{ACCENT_FILL}" stroke="{ACCENT}"'
        elif k == "frozen":
            attrs = f'fill="{SURFACE}" stroke="{LINE}" stroke-dasharray="3 2"'
        else:
            attrs = f'fill="{SURFACE}" stroke="{DATA_STROKE}"'
        out.append(f'<rect x="{x}" y="{y - 10}" width="16" height="11" rx="2" {attrs} stroke-width="1.2"/>')
        out.append(f'<text x="{x + 22}" y="{y}" font-size="11" fill="{TEXT_2}">{labels[k]}</text>')
        x += 22 + len(labels[k]) * 6 + 26
    return out


def render(name, rows, edges, kinds=("step", "frozen", "data")):
    """rows must already be laid out (edges are computed from box positions)."""
    width = max(b.x + b.w for row in rows for b in row) + MARGIN
    height = max(b.y + b.h for row in rows for b in row) + MARGIN + 22
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="{FONT}">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/>'
        '</marker></defs>',
        f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
    ]
    for pts in edges:
        parts.append(path_svg(pts))
    for row in rows:
        for b in row:
            parts.extend(box_svg(b))
    parts.extend(legend(height - MARGIN + 4, kinds))
    parts.append("</svg>")
    out = ROOT / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


def chain(row):
    return [right(a, b) for a, b in zip(row, row[1:])]


# 01: main.py (split, data_augment, two SFT stages, hard-example mining, get_majority_votes)
def pathology():
    data = Box("data", "9,158 labeled MCQs", ["dataset/dataset.csv"], "data")
    split = Box("split", "80/10/10 split", ["7,326 train", "916 val, 916 test"], "data")
    aug = Box("aug", "Distractor replacement", ["resample 3 wrong options", "train set -> 14,652"])
    s1 = Box("s1", "Stage 1: completion-only SFT", ["Llama-3.2-1B, 4-bit, LoRA r=256", "LR 3e-5, 2 epochs"])
    mine = Box("mine", "Hard-example mining", ["greedy predict on 7,326 train", "wrong = hard, right = easy"])
    s2 = Box("s2", "Stage 2 retrain", ["hard x2 + easy (up to 3x hard)", "LR 5e-7, 2 epochs"])
    vote = Box("vote", "Majority vote", ["5 samples per question, T=0.7"])
    out = Box("out", "Answer letter", ["A / B / C / D"], "data")
    r1, r2 = [data, split, aug, s1], [mine, s2, vote, out]
    layout([r1, r2])
    render("01-pathology-mcqa-lora/figures/pipeline.svg", [r1, r2],
           chain(r1) + chain(r2) + [down(s1, mine)], kinds=("step", "data"))


# 02: pipeline/rag_pipeline.py, RAGPipeline.process_paper and Retriever.retrieve
def rag():
    paper = Box("paper", "Paper full_text", [], "data")
    chunk = Box("chunk", "Sentence chunking", ["~200-char child chunks", "parent window up to 1,200 chars"])
    index = Box("index", "Per-paper index", ["FAISS (arctic-embed-l-v2.0)", "+ BM25"])
    q = Box("q", "Question", [], "data")
    qv = Box("qv", "Query expansion", ["query variants", "HyDE passage from the LLM"])
    search = Box("search", "Dense + BM25 search", ["top 60 each"])
    rrf = Box("rrf", "RRF fusion", ["k=60, keep 30"])
    rr = Box("rr", "Cross-encoder rerank", ["bge-reranker-v2-m3", "+1.5 for routed sections"])
    dk = Box("dk", "Dynamic K", ["score > 0, cut at gap 2.0"])
    llm = Box("llm", "Answer generation", ["Llama-3.2-3B via OpenRouter", "type-aware prompt, IDK retry"])
    ans = Box("ans", "Answer", ["snapped to paper text"], "data")
    ref = Box("ref", "Evidence refinement", ["cross-encoder re-scores", "sentences and windows"])
    ev = Box("ev", "Evidence spans", [], "data")
    r1 = [paper, chunk, index]
    r2 = [q, qv, search, rrf, rr]
    r3 = [dk, llm, ans, ref, ev]
    layout([r1, r2, r3])
    edges = [right(paper, chunk), right(chunk, index)]
    edges += chain(r2)
    edges.append(down(index, search))
    edges.append(down(rr, dk, ax=0.25))
    edges += [right(dk, llm), right(llm, ans)]
    edges.append(down(rr, ref, ax=0.75))
    edges.append(right(ref, ev))
    render("02-research-paper-rag/figures/pipeline.svg", [r1, r2, r3], edges, kinds=("step", "data"))


# 03: parse.py (sections, chunks), inference.py (Retriever, ENSEMBLE_SEEDS), train.py (sampler)
def hallucination():
    pdf = Box("pdf", "Paper PDF", [], "data")
    parse = Box("parse", "Font-aware section parsing", ["PyMuPDF spans: size, bold"])
    chunk = Box("chunk", "Section-aware chunks", ["target 6,800 chars"])
    st = Box("st", "Review statement", [], "data")
    ret = Box("ret", "Dense + BM25, RRF", ["bge-large-en-v1.5 embeddings"])
    rr = Box("rr", "Rerank, keep top 5", ["bge-reranker-v2-m3"])
    clf = Box("clf", "Qwen2.5-3B + QLoRA", ["3 adapters (3 seeds), greedy", "class-balanced training sampler"])
    vote = Box("vote", "Majority vote", ["fixed seed order"])
    out = Box("out", "1 of 5 types", [], "data")
    r1 = [pdf, parse, chunk]
    r2 = [st, ret, rr]
    r3 = [clf, vote, out]
    layout([r1, r2, r3])
    edges = chain(r1) + chain(r2) + chain(r3) + [down(chunk, ret), down(rr, clf)]
    render("03-hallucination-type-classification/figures/pipeline.svg", [r1, r2, r3], edges,
           kinds=("step", "data"))


# 05: reproduce.py steps 1-6 (dataset.py, edm.py, pool.py, fidselect.py, decode_sel.py)
def latent_faces():
    img = Box("img", "5,500 faces + flips", ["256x256 RGB"], "data")
    enc = Box("enc", "VAE encoder", ["sd-vae-ft-mse"], "frozen")
    cache = Box("cache", "Latent cache", ["posterior mean, std", "4x32x32, fp16"])
    train = Box("train", "EDM training", ["UNet2DModel, ~70M params", "sigma_data measured, EMA"])
    ck = Box("ck", "Two EMA checkpoints", ["D_main: best EMA", "D_bad: EMA at step 4,000"])
    samp = Box("samp", "Heun sampler, 50 steps", ["autoguidance w=1.0", "+ moment matching"])
    pool = Box("pool", "Candidate pool", ["50,000 latents", "+ Inception features"])
    sel = Box("sel", "FID-guided selection", ["3,000 of 50,000", "40k incremental swaps"])
    dec = Box("dec", "VAE decoder", ["sd-vae-ft-mse"], "frozen")
    out = Box("out", "3,000 PNGs", ["256x256"], "data")
    r1 = [img, enc, cache, train, ck]
    r2 = [samp, pool, sel, dec, out]
    layout([r1, r2])
    edges = chain(r1) + chain(r2) + [down(ck, samp)]
    render("05-latent-diffusion-face-generation/figures/pipeline.svg", [r1, r2], edges)


# 06: scripts/model.py (Conditioning, UNet), edm.py, train.py, sample.py, select.py
def conditional_edm():
    pr = Box("pr", "Prompt", ["(animal, object)"], "data")
    clip = Box("clip", "CLIP ViT-B/32 text", ["pooled, cached per prompt"], "frozen")
    cond = Box("cond", "Conditioning MLP", ["CLIP + animal + object emb.", "null emb. at p=0.15 (CFG)"])
    unet = Box("unet", "EDM UNet, ~54M params", ["AdaGN res blocks", "attention at 16x16, 8x8"])
    samp = Box("samp", "Heun sampler + CFG", ["Karras sigma schedule"])
    pool = Box("pool", "Oversampled pool", ["w in {2, 3, 4, 5, 6, 8}"])
    sel = Box("sel", "Per-pair selection", ["20 images per prompt", "min FID proxy, CLIP-T floor"])
    out = Box("out", "2,000 images", ["64x64"], "data")
    refs = Box("refs", "Train-set Inception stats", ["FID proxy reference"], "data")
    r1 = [pr, clip, cond, unet]
    r2 = [samp, pool, sel, out]
    r3 = [refs]
    layout([r1, r2, r3])
    # place the reference box under the selection box
    refs.x = sel.x + (sel.w - refs.w) / 2
    edges = chain(r1) + chain(r2) + [down(unet, samp), up(refs, sel)]
    render("06-conditional-edm-image-generation/figures/pipeline.svg", [r1, r2, r3], edges)


if __name__ == "__main__":
    pathology()
    rag()
    hallucination()
    latent_faces()
    conditional_edm()
