"""Draw one weight matrix per paper without a router: which weights each model size or stage uses.

Rows are outputs (neurons), columns are inputs. Sizes are scaled down.
"""
import pathlib

from PIL import Image, ImageDraw, ImageFont

CELL = 26

# Nested sizes: darker means the weight is in more of the models
TIER = [(16, 52, 110), (31, 95, 191), (108, 155, 224), (188, 211, 244)]
UNUSED = (222, 222, 222)
COPIED = (122, 74, 170)
ZERO = (255, 255, 255)
NEW = (240, 150, 20)
TRAINED = (32, 140, 80)
INK = (30, 30, 30)
MUTED = (110, 110, 110)


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


def panel(title, rows, columns, cell, axis="inputs →"):
    """cell(row, column) returns a colour, or (colour, letter)."""
    return dict(title=title, rows=rows, columns=columns, cell=cell, axis=axis)


def side_label(image, text, x, y):
    label = Image.new("RGB", (110, 20), "white")
    ImageDraw.Draw(label).text((55, 10), text, fill=INK, font=font(13), anchor="mm")
    image.paste(label.rotate(90, expand=True), (x, y - 55))


def draw(path, spec):
    panels, gap, top = spec["panels"], 56, 62
    widths = [max(p["columns"] * CELL, int(font(15, True).getlength(p["title"]))) for p in panels]
    grid_height = max(p["rows"] for p in panels) * CELL
    legend = spec["legend"]
    body = sum(widths) + gap * (len(panels) - 1)
    width = max(body + 120, 760)
    legend_rows = [legend[i:i + 3] for i in range(0, len(legend), 3)]
    height = top + grid_height + 30 + 26 * len(legend_rows) + 62
    image = Image.new("RGB", (width, height), "white")
    canvas = ImageDraw.Draw(image)
    x0 = (width - body) // 2
    for index, (p, panel_width) in enumerate(zip(panels, widths)):
        centre = x0 + panel_width / 2
        left = int(centre - p["columns"] * CELL / 2)
        canvas.text((centre, 20), p["title"], fill=INK, font=font(15, True), anchor="mm")
        canvas.text((centre, 45), p["axis"], fill=MUTED, font=font(13), anchor="mm")
        for row in range(p["rows"]):
            for column in range(p["columns"]):
                value = p["cell"](row, column)
                colour, letter = value if isinstance(value[0], tuple) else (value, "")
                x, y = left + column * CELL, top + row * CELL
                outline = (170, 170, 170) if colour == ZERO else None
                canvas.rectangle([x + 1, y + 1, x + CELL - 2, y + CELL - 2], fill=colour, outline=outline)
                if letter:
                    ink = INK if sum(colour) > 450 else "white"
                    canvas.text((x + CELL / 2, y + CELL / 2), letter, fill=ink, font=font(13, True), anchor="mm")
        if "row_names" in spec:
            for row, name in enumerate(spec["row_names"]):
                canvas.text((left - 8, top + row * CELL + CELL / 2), name, fill=INK, font=font(13), anchor="rm")
        elif index == 0:
            side_label(image, "← outputs", left - 28, top + p["rows"] * CELL // 2)
        x0 += panel_width + gap

    y = top + grid_height + 24
    for entries in legend_rows:
        sizes = [24 + canvas.textlength(text, font=font(13)) + 22 for text, _ in entries]
        x = (width - sum(sizes)) / 2
        for (text, colour), size in zip(entries, sizes):
            canvas.rectangle([x, y, x + 16, y + 16], fill=colour, outline=(120, 120, 120))
            canvas.text((x + 24, y + 8), text, fill=INK, font=font(13), anchor="lm")
            x += size
        y += 26
    canvas.text((width / 2, y + 12), spec["note"], fill=INK, font=font(13), anchor="mm")
    canvas.text((width / 2, y + 34), spec.get("caveat", "Toy: sizes scaled down."), fill=MUTED,
                font=font(12), anchor="mm")
    image.save(path, optimize=True)


def nested_square(side):
    """Width k uses the top-left block, so a weight belongs to the smallest block that holds it."""
    return lambda row, column: TIER[max(row, column) * 4 // side]


def slimmable_spec():
    return dict(
        panels=[panel("One layer", 8, 8, nested_square(8))],
        legend=[("in all four widths", TIER[0]), ("widths 0.5 to 1", TIER[1]), ("widths 0.75 and 1", TIER[2]),
                ("full width only", TIER[3])],
        note="A narrower model is the top-left corner of the wider one. Only batch norm is separate per width.",
    )


def once_for_all_spec():
    def expansion(row, column):
        return TIER[0] if row < 6 else TIER[1] if row < 8 else TIER[2]

    def kernel(row, column):
        ring = max(abs(row - 3), abs(column - 3))
        return TIER[0] if ring <= 1 else TIER[1] if ring == 2 else TIER[2]

    return dict(
        panels=[panel("Expansion weights", 12, 2, expansion, axis="channels →"),
                panel("One 7×7 depthwise kernel", 7, 7, kernel, axis="")],
        legend=[("every ratio, down to the 3×3 kernel", TIER[0]), ("ratio 4 and 6, or kernel 5 and 7", TIER[1]),
                ("ratio 6 only, or kernel 7 only", TIER[2])],
        note="Smaller kernels are the centre of the larger one, passed through a small learned matrix.",
    )


def matformer_spec():
    return dict(
        panels=[panel("First feed-forward matrix (W1)", 8, 4,
                      lambda row, column: TIER[0 if row < 1 else 1 if row < 2 else 2 if row < 4 else 3])],
        legend=[("S, M, L, XL", TIER[0]), ("M, L, XL", TIER[1]), ("L, XL", TIER[2]), ("XL only", TIER[3])],
        note="Each size takes the first rows of the feed-forward matrix; attention is shared by all.",
    )


def rbdc_spec():
    def stage(block, copied_block):
        """block: side of one model's matrix. copied_block: side of the trained matrices it starts from."""

        def cell(row, column):
            if row // block != column // block:
                return UNUSED
            if copied_block is None:
                return TRAINED
            return COPIED if row // copied_block == column // copied_block else (ZERO, "0")

        return cell

    return dict(
        panels=[panel("Stage 1: four narrow", 8, 8, stage(2, None)), panel("Stage 2: two", 8, 8, stage(4, 2)),
                panel("Stage 3: full width", 8, 8, stage(8, 4))],
        legend=[("random start", TRAINED), ("copied from the last stage", COPIED), ("starts at zero", ZERO),
                ("in no model yet", UNUSED)],
        note="Each stage places two trained models on the diagonal; every weight, zeros included, then trains.",
    )


def net2net_spec():
    def incoming(row, column):
        return (COPIED, "c") if row == 3 else COPIED if row == 1 else TIER[1]

    def outgoing(row, column):
        return (NEW, "½") if column in (1, 3) else TIER[1]

    return dict(
        panels=[panel("Wider: into the layer", 4, 3, incoming),
                panel("Wider: out of the layer", 2, 4, outgoing),
                panel("Deeper: new layer", 4, 4, lambda r, c: (TRAINED, "1") if r == c else (ZERO, "0"))],
        legend=[("teacher weight, unchanged", TIER[1]), ("copied unit (c = the copy)", COPIED),
                ("halved between the two copies", NEW), ("identity", TRAINED), ("zero", ZERO)],
        note="The grown network computes the same function as before, then trains every weight.",
    )


def slem_spec():
    pairs = {0: "A", 3: "A", 1: "B", 6: "B"}

    def before(row, column):
        return (NEW, pairs[column]) if column in pairs else TIER[1]

    def after(row, column):
        return (COPIED, "AB"[column]) if column < 2 else TIER[1]

    return dict(
        panels=[panel("Before: 8 experts", 3, 8, before, axis="experts →"),
                panel("After: 6 stored", 3, 6, after, axis="experts →")],
        row_names=["gate", "up", "down"],
        legend=[("kept as it was", TIER[1]), ("paired up, then thrown away", NEW), ("new merged expert", COPIED)],
        note="Each pair of similar experts is replaced by one that a small autoencoder decodes.",
        caveat="Toy: one layer. Pairs can also span two layers.",
    )


SPECS = {
    "slimmable-networks": slimmable_spec(),
    "once-for-all": once_for_all_spec(),
    "matformer": matformer_spec(),
    "rbdc": rbdc_spec(),
    "net2net": net2net_spec(),
    "slem": slem_spec(),
}


if __name__ == "__main__":
    root = pathlib.Path(__file__).parent
    for folder, spec in SPECS.items():
        draw(root / folder / "weight_matrix.png", spec)
        print(folder)
