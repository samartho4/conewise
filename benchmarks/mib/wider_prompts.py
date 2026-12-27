"""More varied prompts for the two small tasks of MIB: indirect objects (IOI) and copied colours (multiple choice).

The leaderboard scores circuits on names, objects and nouns that the public data does not contain.  A circuit that was
found on 44 names can depend on them without anybody noticing.  So the entry was trained on the sentence patterns of the
public training and validation splits, filled with more names and objects, and checked on yet other ones:

    train, held_out = wider("ioi", tokenizer)

Nothing that occurs in the public *test* split is used for training: its names, objects and nouns are read only to keep
them out of the lists below.
"""

import random

from datasets import load_dataset

from conewise import PairBatch
from conewise.mib import TASKS, pairs_from_rows

NAMES = """
Aaron Abby Abigail Adam Adrian Alan Albert Alex Alexander Alexandra Alfred Alice Alicia Allison Amanda Amber Amy
Andrea Andrew Angela Anna Anne Anthony Arthur Ashley Austin Barbara Beth Betty Blake Bob Brad Bradley Brandon
Brenda Brian Brooke Bruce Bryan Caleb Calvin Cameron Carl Carlos Carol Caroline Carrie Catherine Charles Charlie
Charlotte Chelsea Chris Christian Christina Christine Christopher Claire Clara Colin Connor Craig Crystal Curtis
Cynthia Dale Dan Dana Daniel Danny Darren Dave David Dean Deborah Dennis Derek Diana Diane Don Donald Donna
Dorothy Doug Douglas Dylan Earl Ed Eddie Edward Edwin Elaine Eleanor Elizabeth Ellen Emily Emma Eric Erica Erik
Erin Ethan Eva Evan Evelyn Felix Florence Frances Francis Frank Fred Gabriel Gary Gavin Gene George Gerald Gina
Glenn Gloria Gordon Grace Graham Greg Gregory Hannah Harold Harry Harvey Heather Helen Henry Holly Howard Hugh
Ian Irene Isaac Ivan Jack Jackie Jacob Jake James Jamie Jan Jane Janet Jason Jay Jean Jeff Jeffrey Jennifer
Jenny Jeremy Jerry Jesse Jessica Jill Jim Jimmy Joan Joanna Joe Joel John Johnny Jon Jonathan Jordan Joseph Josh
Joshua Joyce Juan Judith Judy Julia Julian Julie Justin Karen Karl Kate Katherine Kathleen Kathy Katie Keith
Kelly Ken Kenneth Kevin Kim Kimberly Kristen Kristin Kyle Lance Larry Laura Lauren Lawrence Leah Lee Leo Leon
Leonard Leslie Lewis Linda Lisa Liz Logan Lois Louis Louise Lucas Lucy Luis Luke Lynn Marcus Margaret Maria
Marie Mario Marion Mark Marshall Martha Martin Marvin Mary Mason Matt Matthew Max Megan Melissa Michael Michelle
Mike Mitchell Molly Monica Morgan Nancy Natalie Nathan Neil Nicholas Nick Nicole Nina Noah Nora Norman Oliver
Olivia Oscar Owen Pamela Patricia Patrick Paul Paula Pete Peter Phil Philip Phillip Rachel Ralph Randy Ray
Raymond Rebecca Richard Rick Rob Robert Roberta Robin Rodney Roger Ron Ronald Rose Ross Roy Russell Ruth Ryan
Sally Sam Samantha Samuel Sandra Sandy Sara Sarah Scott Sean Seth Shannon Sharon Shawn Shirley Simon Sophia
Sophie Spencer Stanley Stephanie Stephen Steve Steven Stuart Sue Susan Suzanne Sydney Sylvia Tara Ted Teresa
Terry Theodore Theresa Thomas Tiffany Tim Timothy Tina Todd Tom Tommy Tony Tracy Travis Trevor Tyler Vanessa
Vernon Veronica Vicki Victor Victoria Vincent Virginia Walter Wanda Warren Wayne Wendy Wesley William Zach
Zachary""".split()

# "~" stands for a space inside an object
OBJECTS = """
balloon ball basketball bell bicycle bike blouse boot bouquet bowl briefcase brochure cake candle candy card
carpet carrot cat catalog cello certificate chain check chessboard chocolate coat coin collar comb cookie
costume crown diary dictionary diamond dog doll dress drum envelope fan feather flag flower flute folder
football fork gift guitar handkerchief handbag harmonica hoodie journal kite ladder lantern laptop leaf lemon
letter lollipop map medal melon menu mirror mitten notebook novel painting pamphlet pancake pebble pen pencil
photo piano pie pillow pizza postcard poster potato present puppet puppy puzzle quilt radio ring robe ruler
sandwich scarf sculpture seashell shell shoe skateboard snack snowball sock spoon stamp sticker stone sweater
teapot teddy tent ticket tiara toothbrush toy trophy trumpet tulip vase violin wallet watch whistle wig
bottle~of~wine bottle~of~water box~of~chocolates bag~of~apples cup~of~tea piece~of~cake pair~of~socks
pair~of~shoes loaf~of~bread jar~of~honey""".split()

COLOURS = "gray yellow green red brown white blue pink black purple orange".split()

# "*" marks nouns that take "is" instead of "are"
NOUNS = {
    "brown": """
acorns, walnuts, almonds, pretzels, saddles, beavers, monkeys, teddy bears, tree trunks, cardboard*, mud*,
cinnamon*, maple syrup*, gingerbread*, a wooden spoon*, a wooden chair*, pinecones, doormats, leather belts,
dates, potatoes, soy sauce*, chestnuts, hedgehogs, horses, leather boots, wicker baskets, guitars, wallets,
walruses, turkeys, owls, sparrows, moose, rum barrels""",
    "white": """
swans, sugar*, salt*, flour*, cotton*, chalk*, igloos, bathtubs, toilets, refrigerators, marshmallows, vanilla
ice cream*, yogurt*, mozzarella*, ghosts, golf balls, lab coats, envelopes, tofu*, sheep, daisies, pearls,
mayonnaise*, sour cream*, a snowflake*, doves, napkins, eggs, coconut milk*, seagulls, an iceberg*""",
    "green": """
spinach*, broccoli*, celery*, lettuce*, cacti, pickles, avocados, zucchinis, asparagus*, turtles, clovers,
ferns, iguanas, grasshoppers, mint leaves, artichokes, olives, pesto*, kale*, cabbage*, pine trees, palm trees,
chalkboards, caterpillars, lily pads, parrots""",
    "gray": """
rhinos, mice, sharks, wolves, concrete*, ash*, nails, hammers, bolts, wrenches, toasters, staplers, manhole
covers, battleships, tombstones, squirrels, pigeons, donkeys, whales, parking meters, steel*, keys, a paper
clip*, lead*, cement*, anchors, garbage cans, faucets""",
    "yellow": """
bananas, canaries, sunflowers, daffodils, mustard*, butter*, the sun*, chicks, sponges, custard*, a banana*,
ducklings, a canary*, dandelions, highlighters, cornbread*, bulldozers, pencils, a lightning bolt*""",
    "black": """
crows, tires, coal*, bowling balls, top hats, pianos, gorillas, licorice*, charcoal*, vinyl records, hockey
pucks, briefcases, asphalt*, ink*, frying pans, speakers, televisions, cameras, a black hole*, poppy seeds,
microphones, umbrellas, ants""",
    "red": """
fire trucks, fire hydrants, apples, blood*, lobsters, cardinals, barns, bricks, cranberries, tomato sauce*,
pomegranates, chili peppers, poppies, salsa*, a ruby*, rubies, crabs, boxing gloves, lipstick*, candy apples""",
    "blue": """
blueberries, the sky*, sapphires, swimming pools, police uniforms, blue whales, mailboxes, recycling bins, a
sapphire*, denim*, forget-me-nots, water*, the sea*""",
    "pink": """
pigs, bubble gum*, cotton candy*, peonies, ham*, shrimp, piglets, a pig*, tongues, ballet slippers, erasers,
grapefruits, strawberry milk*, carnations, strawberry ice cream*, earthworms""",
    "purple": """
violets, amethysts, lilacs, grape juice*, figs, an amethyst*, irises, an orchid*, plum jam*, grape jelly*,
blackberries""",
    "orange": """
pumpkins, traffic cones, basketballs, tigers, clownfish, sweet potatoes, tangerines, papayas, foxes, orangutans,
cheddar cheese*, a pumpkin*, persimmons, life jackets, monarch butterflies, marmalade*, cantaloupes, a traffic
cone*, a basketball*, butternut squash*""",
}


def _rows(task, split):
    name, config = TASKS[task]
    return load_dataset(name, config, split=split)


def _values(rows, key):
    return sorted({m[key] for m in rows["metadata"]})


# --------------------------------------------------------------------------------------------------
# "After Carl and Maria went to the zoo, Carl gave a kite to"  ->  Maria
# --------------------------------------------------------------------------------------------------
def fill(patterns, names, things, places, n, seed):
    """``n`` rows in the format of the benchmark's dataset."""
    r, out = random.Random(seed), []
    for _ in range(n):
        pattern = r.choice(patterns)
        receiver, giver = r.sample(names, 2)
        a, b = (giver, receiver) if r.random() < 0.5 else (receiver, giver)
        words = {"name_A": a, "name_B": b, "place": r.choice(places), "object": r.choice(things)}
        out.append({
            "template": pattern,
            "metadata": {"indirect_object": receiver, "subject": giver, "random_c": giver},
            "prompt": pattern.format(name_C=giver, **words),
            "s2_io_flip_counterfactual": {"prompt": pattern.format(name_C=receiver, **words)},
        })  # fmt: skip
    return out


def names_task(tokenizer, n: int, n_held: int, seed: int) -> tuple[list, list]:
    public = {split: _rows("ioi", split) for split in ("train", "validation", "test")}
    train, valid = public["train"], public["validation"]
    known = {v for rows in public.values() for k in ("subject", "indirect_object", "random_a", "random_b", "random_c")
             for v in _values(rows, k)}  # fmt: skip
    objects = {v for rows in public.values() for v in _values(rows, "object")}
    r = random.Random(0)
    names = sorted({w for w in NAMES if w not in known and len(tokenizer(" " + w, add_special_tokens=False)["input_ids"]) == 1})
    r.shuffle(names)
    things = sorted({w.replace("~", " ") for w in OBJECTS} - objects)
    r.shuffle(things)
    patterns = sorted(set(train["template"])) + sorted(set(valid["template"]))

    both = [_values(train, k) + _values(valid, k) for k in ("subject", "object", "place")]
    return (
        fill(patterns, both[0] + sorted(names[::2]), both[1] + sorted(things[::2]), both[2], n, seed),
        fill(patterns, sorted(names[1::2]), sorted(things[1::2]), _values(valid, "place"), n_held, seed + 72),
    )


# --------------------------------------------------------------------------------------------------
# "Question: Swans are white. What color are swans?  A. red  B. white  C. pink  D. blue  Answer:"  ->  B
# --------------------------------------------------------------------------------------------------
def _stem(noun):
    first, _, rest = noun.lower().partition(" ")
    return (rest if first in ("a", "an", "the") and rest else noun.lower()).rstrip("s")


def ask(nouns, n, seed, natural):
    """``n`` questions; a share of ``natural`` gives the noun its usual colour."""
    r, out = random.Random(seed), []
    for _ in range(n):
        noun, verb, colour = r.choice(nouns)
        colour = colour if r.random() < natural else r.choice(COLOURS)
        options = r.sample([c for c in COLOURS if c != colour], 3)
        answer = r.randrange(4)
        options.insert(answer, colour)
        question = f"{noun[0].upper()}{noun[1:]} {verb} {colour}. What color {verb} {noun}?"
        row = {"answerKey": answer}
        for target, labels in ((row, list("ABCD")), (row.setdefault("symbol_counterfactual", {}), [1, 2, 3, 4])):
            lines = "\n".join(f"{a}. {b}" for a, b in zip(labels, options))
            target["prompt"] = f"Question: {question}\n{lines}\nAnswer:"
            target["choices"], target["answerKey"] = {"label": labels, "text": options}, answer
        out.append(row)
    return out


def parse(groups):
    """``(noun, verb, colour)`` from lists like ``NOUNS``."""
    nouns = [(" ".join(noun.split()), colour) for colour, group in groups.items() for noun in group.split(",")]
    return [(noun.rstrip("*"), "is" if noun.endswith("*") else "are", colour) for noun, colour in nouns]


def colour_task(tokenizer, n: int, n_held: int, seed: int) -> tuple[list, list]:
    public, seen = [], set()
    for split in ("train", "validation", "test"):
        for row in _rows("mcqa", split):
            seen.add(_stem(row["elements"][0]))
            if split != "test":
                public.append((*row["elements"], row["choices"]["text"][row["answerKey"]]))
    new = parse(NOUNS)
    new = [x for x in new if _stem(x[0]) not in seen]
    random.Random(0).shuffle(new)

    return ask(public + new[::2], n, seed, 0.8), ask(new[1::2], n_held, seed + 72, 1.0)


def wider(task: str, tokenizer, n: int = 12_000, n_held: int = 512, seed: int = 5) -> tuple[PairBatch, PairBatch]:
    """``(training prompts, held-out prompts)``.  They share sentence patterns, but no names, objects or new nouns."""
    rows = {"ioi": names_task, "mcqa": colour_task}[task](tokenizer, n, n_held, seed)
    return tuple(pairs_from_rows(task, r, tokenizer) for r in rows)
