"""Draw one routing matrix per paper: which experts each token runs, and what teaches the router.

Rows are tokens, columns are experts. Sizes are scaled down and the router scores are random stand-ins.
"""
import pathlib
import random

from PIL import Image, ImageDraw, ImageFont

TOKENS = 12
CELL = 30

RUN_STRONG = (31, 95, 191)
RUN_FADED = (172, 200, 242)
SHARED = (122, 74, 170)
STAND_IN = (240, 150, 20)
SKIPPED = (222, 222, 222)
TASK = (32, 140, 80)
BALANCE = (240, 150, 20)
INK = (30, 30, 30)
MUTED = (110, 110, 110)


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


def mix(strong, faded, weight):
    """weight 1 gives the strong colour, 0 the faded one."""
    return tuple(round(f + (s - f) * weight) for s, f in zip(strong, faded))


def router_scores(experts, seed):
    """Some experts are more popular than others, which is what load balancing fights."""
    rng = random.Random(seed)
    popularity = [rng.random() for _ in range(experts)]
    return [[0.6 * popularity[e] + rng.random() for e in range(experts)] for _ in range(TOKENS)]


def top_k(scores, k):
    return [set(sorted(range(len(row)), key=row.__getitem__, reverse=True)[:k]) for row in scores]


def draw(path, spec):
    columns = spec["columns"]
    panel_width, gap, side_margin, top = columns * CELL, spec.get("gap", 70), 60, 58
    grid_height = TOKENS * CELL
    bias = spec.get("bias")
    width = max(2 * panel_width + gap + 2 * side_margin, 760)
    height = top + grid_height + (44 if bias else 0) + 122
    image = Image.new("RGB", (width, height), "white")
    canvas = ImageDraw.Draw(image)
    left = (width - 2 * panel_width - gap) // 2
    titles = spec.get("titles", ("Forward: experts run", "Backward: router learns from"))
    panels = list(zip(titles, (spec["forward"], spec["backward"])))
    for position, (title, rule) in enumerate(panels):
        x0 = left + position * (panel_width + gap)
        canvas.text((x0 + panel_width / 2, 18), title, fill=INK, font=font(17, bold=True), anchor="mm")
        for label, start, end in spec.get("headers", [("experts →", 0, columns)]):
            canvas.text((x0 + (start + end) * CELL / 2, 43), label, fill=MUTED, font=font(13), anchor="mm")
        for token in range(TOKENS):
            for expert in range(columns):
                x, y = x0 + expert * CELL, top + token * CELL
                box = [x + 1, y + 1, x + CELL - 2, y + CELL - 2]
                state = rule(token, expert)
                if state == "task+balance":
                    canvas.rectangle(box, fill=TASK)
                    canvas.polygon([(box[2], box[1]), (box[2], box[1] + 14), (box[2] - 14, box[1])], fill=BALANCE)
                    continue
                if str(state).startswith("part:"):  # only the first fraction of the expert's units run
                    canvas.rectangle(box, fill=SKIPPED)
                    end = box[0] + round((box[2] - box[0]) * float(state[5:]))
                    canvas.rectangle([box[0], box[1], end, box[3]], fill=RUN_STRONG)
                    continue
                if str(state).startswith("free:"):
                    canvas.rectangle(box, fill="white", outline=RUN_STRONG, width=2)
                    canvas.text((x + CELL / 2, y + CELL / 2), state[5:], fill=RUN_STRONG, font=font(14, True),
                                anchor="mm")
                    continue
                colour = {"task": TASK, "balance": BALANCE, "shared": SHARED, "stand-in": STAND_IN,
                          "skipped": SKIPPED, "none": SKIPPED}.get(state)
                if colour is None:  # a number is the router weight of an expert that ran
                    colour = mix(RUN_STRONG, RUN_FADED, state)
                canvas.rectangle(box, fill=colour)
        for token in range(spec.get("split_every", TOKENS), TOKENS, spec.get("split_every", TOKENS)):
            y = top + token * CELL
            canvas.line([x0 - 8, y, x0 + panel_width + 8, y], fill=INK, width=3)
        for column in spec.get("column_splits", []):
            x = x0 + column * CELL
            canvas.line([x, top - 6, x, top + grid_height + 6], fill=INK, width=2)
    if bias:
        y = top + grid_height + 6
        for expert, value in enumerate(bias):
            x = left + expert * CELL
            canvas.rectangle([x + 1, y, x + CELL - 2, y + 24], outline=(150, 150, 150))
            canvas.text((x + CELL / 2, y + 12), value, fill=INK, font=font(14, True), anchor="mm")
        canvas.text((left + panel_width + 8, y + 12), "bias", fill=MUTED, font=font(13), anchor="lm")
    label = Image.new("RGB", (100, 20), "white")
    ImageDraw.Draw(label).text((50, 10), "← tokens", fill=INK, font=font(14), anchor="mm")
    image.paste(label.rotate(90, expand=True), (left - 30, top + grid_height // 2 - 50))

    y = top + grid_height + (44 if bias else 0) + 24
    for legend in spec["legends"]:
        sizes = [24 + canvas.textlength(text, font=font(13)) + 22 for text, _ in legend]
        x = (width - sum(sizes)) / 2
        for (text, colour), size in zip(legend, sizes):
            if colour == "task+balance":
                canvas.rectangle([x, y, x + 16, y + 16], fill=TASK)
                canvas.polygon([(x + 16, y), (x + 16, y + 10), (x + 6, y)], fill=BALANCE)
            elif colour == "free":
                canvas.rectangle([x, y, x + 16, y + 16], fill="white", outline=RUN_STRONG, width=2)
            else:
                canvas.rectangle([x, y, x + 16, y + 16], fill=colour, outline=(120, 120, 120))
            canvas.text((x + 24, y + 8), text, fill=INK, font=font(13), anchor="lm")
            x += size
        y += 26
    canvas.text((width / 2, y + 10), spec["note"], fill=INK, font=font(13), anchor="mm")
    canvas.text((width / 2, y + 30), spec.get("caveat", "Toy: sizes scaled down, router scores random."), fill=MUTED,
                font=font(12), anchor="mm")
    image.save(path, optimize=True)


def sparse(experts=8, k=2, seed=1, shared=0, skipped_gradient="none", used_gradient="task"):
    """Top-k routing. Shared experts sit in extra columns on the right and are never routed."""
    scores = router_scores(experts, seed)
    chosen = top_k(scores, k)

    def forward(token, expert):
        if expert >= experts:
            return "shared"
        if expert not in chosen[token]:
            return "skipped"
        return min(1.0, scores[token][expert] / 1.5)

    def backward(token, expert):
        if expert >= experts:
            return "none"
        return used_gradient if expert in chosen[token] else skipped_gradient

    return forward, backward


RUN = ("run, darker = larger weight", RUN_STRONG)
SKIP = ("skipped", SKIPPED)
ALWAYS = ("shared, always on", SHARED)
FROM_TASK = ("task loss", TASK)
FROM_BOTH = ("task and balancing loss", "task+balance")
FROM_BALANCE = ("balancing loss only", BALANCE)
NOTHING = ("nothing directly", SKIPPED)


def relu_spec():
    scores = router_scores(8, seed=5)
    used = lambda token, expert: scores[token][expert] > 1.15
    return dict(
        columns=8,
        forward=lambda t, e: min(1.0, scores[t][e] - 0.9) if used(t, e) else "skipped",
        backward=lambda t, e: "task+balance" if used(t, e) else "none",
        legends=[[RUN, SKIP], [FROM_BOTH, NOTHING]],
        note="A gate at zero switches the expert off, so each token runs a different number of them.",
    )


def soft_spec():
    scores = router_scores(8, seed=8)
    return dict(
        columns=8,
        forward=lambda t, e: max(0.0, min(1.0, scores[t][e] / 1.6)),
        backward=lambda t, e: "task",
        legends=[[("mixed in, darker = larger weight", RUN_STRONG)], [FROM_TASK]],
        note="No choice is made: every expert slot takes a weighted average of the tokens.",
    )


def default_spec():
    forward, _ = sparse(k=2, seed=3)
    return dict(
        columns=8,
        forward=lambda t, e: "stand-in" if forward(t, e) == "skipped" else forward(t, e),
        backward=lambda t, e: "task+balance",
        legends=[[RUN, ("not run: stored average output stands in", STAND_IN)], [FROM_BOTH]],
        note="The router gets task gradient for every expert, at the cost of one stored vector each.",
    )


def latent_spec():
    forward, backward = sparse(experts=10, k=4, seed=9, shared=2)
    return dict(
        columns=12,
        headers=[("routed, in a narrow latent space →", 0, 10), ("shared", 10, 12)],
        forward=forward,
        backward=backward,
        legends=[[RUN, SKIP, ALWAYS], [FROM_TASK, NOTHING]],
        note="Narrower routed experts pay for more of them and a larger k.",
    )


def deepseek_spec():
    forward, backward = sparse(experts=12, k=3, seed=2, shared=1, used_gradient="task+balance",
                               skipped_gradient="balance")
    return dict(
        columns=13,
        headers=[("routed, many small experts →", 0, 12), ("shared", 12, 13)],
        forward=forward,
        backward=backward,
        legends=[[RUN, SKIP, ALWAYS], [FROM_BOTH, FROM_BALANCE, ("never routed", SKIPPED)]],
        note="Smaller experts give finer choices; the shared one holds what every token needs.",
    )


def loss_free_spec():
    experts, k, shared = 8, 2, 1
    forward, backward = sparse(experts=experts, k=k, seed=4, shared=shared)
    load = [sum(forward(token, expert) != "skipped" for token in range(TOKENS)) for expert in range(experts)]
    fair = TOKENS * k / experts
    return dict(
        columns=experts + shared,
        headers=[("routed →", 0, experts), ("shared", experts, experts + shared)],
        forward=forward,
        backward=backward,
        bias=["+" if count < fair else "−" if count > fair else "0" for count in load],
        legends=[[RUN, SKIP, ALWAYS], [FROM_TASK, NOTHING]],
        note="Balance comes from a bias used only for picking, nudged by each expert's load, not by gradient.",
    )


def olmoe_spec():
    forward, backward = sparse(k=2, seed=6, used_gradient="task+balance", skipped_gradient="balance")
    return dict(
        columns=8,
        forward=forward,
        backward=backward,
        legends=[[RUN, SKIP], [FROM_BOTH, FROM_BALANCE]],
        note="The load balancing and z-losses reach every router score.",
    )


def moe_plus_plus_spec():
    experts, free = 8, {5: "0", 6: "=", 7: "c"}
    forward, backward = sparse(experts=experts, k=2, seed=12, used_gradient="task+balance",
                               skipped_gradient="balance")

    def forward_free(token, expert):
        state = forward(token, expert)
        return f"free:{free[expert]}" if expert in free and state != "skipped" else state

    def backward_free(token, expert):
        state = backward(token, expert)
        # A picked zero expert outputs nothing, so the task loss cannot reach its weight
        return "balance" if free.get(expert) == "0" else state

    return dict(
        columns=experts,
        headers=[("FFN experts →", 0, 5), ("free", 5, 8)],
        forward=forward_free,
        backward=backward_free,
        legends=[[RUN, SKIP, ("picked zero (0), copy (=) or constant (c)", "free")], [FROM_BOTH, FROM_BALANCE]],
        note="A token that picks free experts runs fewer FFNs.",
    )


def global_batch_spec():
    forward, backward = sparse(k=2, seed=14, shared=1, used_gradient="task+balance", skipped_gradient="balance")
    return dict(
        columns=9,
        headers=[("routed →", 0, 8), ("shared", 8, 9)],
        forward=forward,
        backward=backward,
        split_every=4,
        legends=[[RUN, SKIP, ALWAYS], [FROM_BOTH, FROM_BALANCE, ("never routed", SKIPPED)]],
        note="Lines split micro-batches; the balancing loss counts load across all of them, not within one.",
    )


def trinity_spec():
    experts, k, shared = 8, 2, 1
    forward, backward = sparse(experts=experts, k=k, seed=17, shared=shared, used_gradient="task+balance",
                               skipped_gradient="balance")
    load = [sum(forward(token, expert) != "skipped" for token in range(TOKENS)) for expert in range(experts)]
    fair = TOKENS * k / experts

    def nudge(count):
        if count == fair:
            return "0"
        sign = "+" if count < fair else "−"
        return sign * (2 if abs(count - fair) / fair > 0.5 else 1)

    return dict(
        columns=experts + shared,
        headers=[("routed →", 0, experts), ("shared", experts, experts + shared)],
        forward=forward,
        backward=backward,
        bias=[nudge(count) for count in load],
        legends=[[RUN, SKIP, ALWAYS], [FROM_BOTH, FROM_BALANCE, ("never routed", SKIPPED)]],
        note="The further an expert's load is from its share, the harder its bias is pushed.",
    )


def sparsely_gated_spec():
    forward, backward = sparse(experts=12, k=4, seed=21, used_gradient="task+balance", skipped_gradient="balance")
    return dict(
        columns=12,
        forward=forward,
        backward=backward,
        legends=[[RUN, SKIP], [("task, importance and load losses", "task+balance"), ("load loss only", BALANCE)]],
        note="Noise is added to the scores before the top 4 are picked, so the load loss is differentiable.",
    )


def switch_spec():
    experts, capacity = 8, 2
    scores = router_scores(experts, seed=23)
    taken, chosen = [0] * experts, []
    for row in scores:
        best = max(range(experts), key=row.__getitem__)
        chosen.append(best if taken[best] < capacity else None)
        taken[best] += 1
    assert None in chosen
    return dict(
        columns=experts,
        forward=lambda t, e: min(1.0, scores[t][e] / 1.6) if chosen[t] == e else "skipped",
        backward=lambda t, e: "task+balance" if chosen[t] == e else "balance",
        legends=[[RUN, SKIP], [FROM_BOTH, FROM_BALANCE]],
        note="One expert per token. An empty row found its expert full and passes through the residual.",
    )


def openmoe_spec():
    experts, k, capacity = 8, 2, 4
    scores = router_scores(experts, seed=25)
    taken, chosen = [0] * experts, []
    for picks in top_k(scores, k):
        kept = {e for e in picks if taken[e] < capacity}
        for e in picks:
            taken[e] += 1
        chosen.append(kept)
    assert any(len(kept) < k for kept in chosen)

    def forward(token, expert):
        if expert >= experts:
            return "shared"
        return min(1.0, scores[token][expert] / 1.5) if expert in chosen[token] else "skipped"

    def backward(token, expert):
        if expert >= experts:
            return "none"
        return "task+balance" if expert in chosen[token] else "balance"

    return dict(
        columns=experts + 1,
        headers=[("routed →", 0, experts), ("dense", experts, experts + 1)],
        forward=forward,
        backward=backward,
        legends=[[RUN, ("skipped or dropped", SKIPPED), ("dense FFN, always on", SHARED)],
                 [FROM_BOTH, FROM_BALANCE, ("never routed", SKIPPED)]],
        note="Top 2 of the routed experts; a full expert drops later tokens, and the dense FFN still runs.",
    )


def mixtral_spec():
    forward, backward = sparse(k=2, seed=27)
    return dict(
        columns=8,
        forward=forward,
        backward=backward,
        legends=[[RUN, SKIP], [FROM_TASK, NOTHING]],
        note="The softmax is over the 2 picked scores only, so the other 6 get no gradient at all.",
    )


def matryoshka_spec():
    scores = router_scores(8, seed=29)
    rank = [sorted(range(8), key=row.__getitem__, reverse=True).index for row in scores]
    shade = [1.0, 0.66, 0.33, 0.33, 0.0, 0.0]
    colour = lambda weight: mix(RUN_STRONG, RUN_FADED, weight)
    return dict(
        columns=8,
        titles=("Inference: experts by rank", "Training pass with k = 4"),
        forward=lambda t, e: shade[rank[t](e)] if rank[t](e) < 6 else "skipped",
        backward=lambda t, e: "task" if rank[t](e) < 4 else "none",
        legends=[[("k ≥ 1", colour(1.0)), ("k ≥ 2", colour(0.66)), ("k ≥ 4", colour(0.33)), ("k = 6", colour(0.0)),
                  SKIP], [FROM_TASK, NOTHING]],
        note="A larger k only adds experts, so each smaller choice is a subset of the larger one.",
    )


def grouped_spec():
    groups, size = 4, 3
    routed = groups * size
    scores = router_scores(routed, seed=31)
    chosen = [{max(range(g * size, (g + 1) * size), key=row.__getitem__) for g in range(groups)} for row in scores]

    def forward(token, expert):
        if expert >= routed:
            return "shared"
        if expert not in chosen[token]:
            return "skipped"
        if expert % size == size - 1:
            return "free:0"
        return min(1.0, scores[token][expert] / 1.5)

    return dict(
        columns=routed + 1,
        headers=[(f"group {g + 1}", g * size, (g + 1) * size) for g in range(groups)] + [("shared", routed, routed + 1)],
        column_splits=[g * size for g in range(1, groups + 1)],
        forward=forward,
        backward=lambda t, e: "task" if e in chosen[t] else "none",
        legends=[[RUN, ("picked zero expert", "free"), SKIP, ALWAYS], [FROM_TASK, NOTHING]],
        note="Each group routes its own slice of the hidden state, so every token picks once per group.",
    )


def upcycling_spec():
    experts, per_expert = 8, 3
    scores = router_scores(experts, seed=33)
    picked = [set(sorted(range(TOKENS), key=lambda t: scores[t][e], reverse=True)[:per_expert])
              for e in range(experts)]
    picks = [sum(token in column for column in picked) for token in range(TOKENS)]
    return dict(
        columns=experts,
        forward=lambda t, e: min(1.0, scores[t][e] / 1.5) if t in picked[e] else "skipped",
        backward=lambda t, e: "task" if t in picked[e] and picks[t] > 1 else "none",
        legends=[[("picked by this expert", RUN_STRONG), SKIP], [FROM_TASK, NOTHING]],
        note="Each expert picks 3 tokens. A token picked once has weight 1, which teaches the router nothing.",
    )


def fine_grained_spec():
    experts, per_expert = 12, 2
    scores = router_scores(experts, seed=35)
    picked = [set(sorted(range(TOKENS), key=lambda t: scores[t][e], reverse=True)[:per_expert])
              for e in range(experts)]
    used = [any(token in column for column in picked) for token in range(TOKENS)]
    return dict(
        columns=experts,
        forward=lambda t, e: min(1.0, scores[t][e] / 1.5) if t in picked[e] else "skipped",
        backward=lambda t, e: "task" if t in picked[e] else "none",
        legends=[[("picked by this expert", RUN_STRONG), SKIP], [FROM_TASK, NOTHING]],
        note="Each expert picks 2 tokens, so a token can get several experts or none.",
    )


def flextron_spec():
    scores = router_scores(4, seed=37)
    chosen = [max(range(4), key=row.__getitem__) for row in scores]
    return dict(
        columns=4,
        gap=200,
        headers=[("25 to 100% wide →", 0, 4)],
        forward=lambda t, e: f"part:{(e + 1) / 4}" if chosen[t] == e else "skipped",
        backward=lambda t, e: "task+balance",
        legends=[[("units run (bar length)", RUN_STRONG), SKIP],
                 [("latency loss and surrogate's predicted task loss", "task+balance")]],
        note="One prefix of the importance-sorted units per token; the surrogate reads every router score.",
        caveat="Toy: one elastic layer, random picks. The paper does not say how gradient passes the argmax.",
    )


def mone_spec():
    sizes = [1 / 8, 1 / 4, 1 / 2, 1]
    order = random.Random(39).sample(range(TOKENS), TOKENS)
    chosen = [order[token] * 4 // TOKENS for token in range(TOKENS)]  # every expert gets a fixed share
    return dict(
        columns=4,
        gap=200,
        headers=[("D/8, D/4, D/2, D →", 0, 4)],
        forward=lambda t, e: f"part:{sizes[e]}" if chosen[t] == e else "skipped",
        backward=lambda t, e: "task" if chosen[t] == e else "none",
        legends=[[("dimensions run (bar length)", RUN_STRONG), SKIP], [FROM_TASK, NOTHING]],
        note="One nested expert per token, picked at the first layer and kept in all layers.",
    )


def mose_spec():
    scores = router_scores(8, seed=41)
    chosen = top_k(scores, 2)
    width = lambda token, expert: max(0.25, min(1.0, scores[token][expert] - 0.5))
    return dict(
        columns=8,
        forward=lambda t, e: f"part:{width(t, e)}" if e in chosen[t] else "skipped",
        backward=lambda t, e: "task+balance" if e in chosen[t] else "balance",
        legends=[[("units run (bar length)", RUN_STRONG), SKIP], [FROM_BOTH, FROM_BALANCE]],
        note="Each picked expert runs only its first units. At inference the width can follow the router score.",
    )


# With a softmax router the task loss also moves skipped scores, through the denominator only
SOFTMAX = "Toy: sizes scaled down, scores random. Not drawn: the softmax also moves skipped scores, blind to their output."
SOFTMAX_EXPERTS = ["deepseek-moe", "global-batch-balancing", "olmoe", "moe-plus-plus", "latent-moe",
                   "grouped-moe", "fine-grained-scaling-laws", "matryoshka-moe", "mone", "mose",
                   "switch-transformer", "openmoe"]

SPECS = {
    "global-batch-balancing": global_batch_spec(),
    "trinity-smebu": trinity_spec(),
    "deepseek-moe": deepseek_spec(),
    "aux-loss-free-balancing": loss_free_spec(),
    "olmoe": olmoe_spec(),
    "moe-plus-plus": moe_plus_plus_spec(),
    "relu-moe": relu_spec(),
    "soft-moe": soft_spec(),
    "default-moe": default_spec(),
    "latent-moe": latent_spec(),
    "sparsely-gated-moe": sparsely_gated_spec(),
    "switch-transformer": switch_spec(),
    "openmoe": openmoe_spec(),
    "mixtral": mixtral_spec(),
    "matryoshka-moe": matryoshka_spec(),
    "grouped-moe": grouped_spec(),
    "sparse-upcycling": upcycling_spec(),
    "fine-grained-scaling-laws": fine_grained_spec(),
    "flextron": flextron_spec(),
    "mone": mone_spec(),
    "mose": mose_spec(),
}


if __name__ == "__main__":
    root = pathlib.Path(__file__).parent
    for folder, spec in SPECS.items():
        if folder in SOFTMAX_EXPERTS:
            spec["caveat"] = SOFTMAX
        draw(root / folder / "routing_matrix.png", spec)
        print(folder)
