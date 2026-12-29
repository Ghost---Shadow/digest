"""Draw one attention matrix per paper: what a causal layer keeps, summarises and throws away.

Rows are queries, columns are keys. Sizes are scaled down to 48 tokens so single cells stay visible.
Where the model picks keys by content, the picks here are random stand-ins.
"""
import pathlib
import random

from PIL import Image, ImageDraw, ImageFont

TOKENS = 48
CELL = 10

KEPT = (31, 95, 191)
SUMMARY = (240, 150, 20)
SUMMARY_FADED = (252, 222, 170)
DROPPED = (222, 222, 222)
FUTURE = (255, 255, 255)
GRID = (255, 255, 255)
INK = (30, 30, 30)


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


def mix(strong, faded, weight):
    """weight 1 gives the strong colour, 0 the faded one."""
    return tuple(round(f + (s - f) * weight) for s, f in zip(strong, faded))


def picked_blocks(query, block, how_many, candidates, seed):
    """Stand-in for a learned selector: neighbouring queries tend to agree, but not always."""
    preference = random.Random(seed)
    shared = {index: preference.random() for index in range(TOKENS // block + 1)}
    noise = random.Random(seed * 1000 + query)
    ranked = sorted(candidates, key=lambda index: shared[index] + 0.35 * noise.random(), reverse=True)
    return set(ranked[:how_many])


# Each rule returns the colour of one causal (query, key) cell, with key <= query.

def full(query, key):
    return KEPT


def sliding_window(width):
    return lambda query, key: KEPT if query - key < width else DROPPED


def block_selection(block, how_many, seed):
    """Own block always, plus the best earlier blocks (MoBA, MiniMax Sparse Attention)."""
    def rule(query, key):
        own = query // block
        chosen = picked_blocks(query, block, how_many - 1, range(own), seed) | {own}
        return KEPT if key // block in chosen else DROPPED
    return rule


def token_selection(how_many, seed):
    """Individual tokens by score (DeepSeek Sparse Attention)."""
    def rule(query, key):
        scores = random.Random(seed)
        shared = [scores.random() ** 2 for _ in range(TOKENS)]
        noise = random.Random(seed * 1000 + query)
        ranked = sorted(range(query + 1), key=lambda k: shared[k] + 0.3 * noise.random(), reverse=True)
        return KEPT if key in ranked[:how_many] else DROPPED
    return rule


def native_sparse(block, window, how_many, seed):
    """Exact on a window and a few blocks, a coarse summary of everything else."""
    def rule(query, key):
        chosen = picked_blocks(query, block, how_many, range(1, query // block), seed) | {0}
        exact = query - key < window or key // block in chosen
        return KEPT if exact else SUMMARY
    return rule


def compressed_sparse(window, stride, how_many, seed):
    """DeepSeek-V4 CSA: entry s covers two strides, and only the top entries are attended."""
    def rule(query, key):
        if query - key < window:
            return KEPT
        chosen = picked_blocks(query, stride, how_many, range(query // stride), seed)
        covering = {key // stride, key // stride + 1}
        return SUMMARY if chosen & covering else DROPPED
    return rule


def heavily_compressed(window):
    """DeepSeek-V4 HCA: window plus every older block as one summary each."""
    return lambda query, key: KEPT if query - key < window else SUMMARY


def recurrent_state(chunk, decay):
    """Exact inside the chunk, earlier chunks folded into a fixed-size state that decays."""
    def rule(query, key):
        if key // chunk == query // chunk:
            return KEPT
        return mix(SUMMARY, SUMMARY_FADED, 1 if decay is None else decay ** (query - key - 1))
    return rule


def initial_local_selected(block, local, how_many, seed):
    """First block, the nearest blocks, then the best of the rest (InfLLM-V2)."""
    def rule(query, key):
        own = query // block
        nearby = set(range(max(0, own - local + 1), own + 1)) | {0}
        remaining = range(1, max(1, own - local + 1))
        chosen = nearby | picked_blocks(query, block, how_many, remaining, seed)
        return KEPT if key // block in chosen else DROPPED
    return rule


def log_linear(chunk):
    """Keys fall into power-of-two segments behind the query, each held in its own state."""
    def rule(query, key):
        if key // chunk == query // chunk:
            return KEPT
        level = (query ^ key).bit_length()
        return SUMMARY if level % 2 else SUMMARY_FADED
    return rule


PAPERS = {
    "infllm-v2": [
        ("Sparse mode (long inputs)", initial_local_selected(block=4, local=3, how_many=2, seed=3)),
        ("Dense mode (short inputs)", full),
    ],
    "log-linear-attention": [
        ("Every layer", log_linear(chunk=4)),
    ],
    "native-sparse-attention": [
        ("Every layer", native_sparse(block=3, window=8, how_many=3, seed=4)),
    ],
    "moba": [
        ("MoBA layer", block_selection(block=6, how_many=3, seed=2)),
        ("Full attention layer", full),
    ],
    "deepseek-sparse-attention": [
        ("DSA layer", token_selection(how_many=10, seed=7)),
    ],
    "deepseek-v4-hybrid-attention": [
        ("Compressed Sparse Attention", compressed_sparse(window=8, stride=4, how_many=3, seed=5)),
        ("Heavily Compressed Attention", heavily_compressed(window=8)),
    ],
    "minimax-sparse-attention": [
        ("Head group 1", block_selection(block=4, how_many=3, seed=11)),
        ("Head group 2", block_selection(block=4, how_many=3, seed=23)),
    ],
    "lightning-attention": [
        ("Lightning layer (7 of 8)", recurrent_state(chunk=8, decay=None)),
        ("Softmax layer (1 of 8)", full),
    ],
    "gated-delta-networks": [
        ("Gated DeltaNet layer", recurrent_state(chunk=8, decay=0.94)),
        ("Sliding window layer (hybrid)", sliding_window(12)),
    ],
    "kimi-linear": [
        ("KDA layer (3 of 4)", recurrent_state(chunk=8, decay=0.95)),
        ("Full attention layer (1 of 4)", full),
    ],
}


TOY = "Toy: 48 tokens, sizes scaled down."
RANDOM_PICKS = TOY + " The model picks by content; the picks drawn here are random."
NOTES = {
    "gated-delta-networks": TOY + " Paler means older and more decayed.",
    "kimi-linear": TOY + " Paler means older and more decayed.",
    "lightning-attention": TOY,
    "log-linear-attention": TOY + " Each change of shade starts a new state.",
}


def draw(panels, path, note):
    side, gap, top = TOKENS * CELL, 40, 34
    legend = [("kept exactly", KEPT), ("compressed", SUMMARY), ("thrown away", DROPPED), ("future", FUTURE)]
    used = {rule(q, k) for _, rule in panels for q in range(TOKENS) for k in range(q + 1)}
    shown = [
        (label, colour)
        for label, colour in legend
        if colour in used or colour == FUTURE
        or (colour == SUMMARY and any(c not in (KEPT, DROPPED) for c in used))
    ]
    width = max(len(panels) * side + (len(panels) + 1) * gap, 620)
    image = Image.new("RGB", (width, top + side + 94), "white")
    canvas = ImageDraw.Draw(image)
    left = (width - (len(panels) * side + (len(panels) - 1) * gap)) // 2
    for position, (title, rule) in enumerate(panels):
        x0 = left + position * (side + gap)
        canvas.text((x0 + side / 2, 16), title, fill=INK, font=font(17, bold=True), anchor="mm")
        for query in range(TOKENS):
            for key in range(TOKENS):
                colour = rule(query, key) if key <= query else FUTURE
                x, y = x0 + key * CELL, top + query * CELL
                canvas.rectangle([x, y, x + CELL - 1, y + CELL - 1], fill=colour, outline=GRID)
        canvas.rectangle([x0 - 1, top - 1, x0 + side, top + side], outline=(160, 160, 160))
        canvas.text((x0 + side / 2, top + side + 14), "key →", fill=INK, font=font(14), anchor="mm")
    label = Image.new("RGB", (80, 20), "white")
    ImageDraw.Draw(label).text((40, 10), "← query", fill=INK, font=font(14), anchor="mm")
    image.paste(label.rotate(90, expand=True), (left - 26, top + side // 2 - 40))
    x = (width - sum(34 + canvas.textlength(label, font=font(14)) + 18 for label, _ in shown)) / 2
    for text, colour in shown:
        y = top + side + 40
        canvas.rectangle([x, y, x + 16, y + 16], fill=colour, outline=(120, 120, 120))
        canvas.text((x + 24, y + 8), text, fill=INK, font=font(14), anchor="lm")
        x += 34 + canvas.textlength(text, font=font(14)) + 18
    canvas.text((width / 2, top + side + 78), note, fill=(110, 110, 110), font=font(12), anchor="mm")
    image.save(path, optimize=True)


if __name__ == "__main__":
    root = pathlib.Path(__file__).parent
    for folder, panels in PAPERS.items():
        draw(panels, root / folder / "attention_matrix.png", NOTES.get(folder, RANDOM_PICKS))
        print(folder)
