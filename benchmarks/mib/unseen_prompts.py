"""Prompts for a last check of finished circuits, made only of things that no search has seen.

    prompts = unseen("ioi", tokenizer)

Names, objects and nouns occur neither in any public split of the benchmark nor in ``wider_prompts.py``.  The names task
uses the sentence patterns of the public *test* split.  So these prompts are for reporting; choosing circuits or settings
by them would spoil them.
"""

import random

import wider_prompts as wide

from conewise import PairBatch
from conewise.mib import pairs_from_rows

NAMES = """
Aiden Alina Amelia Andre Angie Antonio Arnold Aubrey Audrey Ava Barry Becky Bella Bernard Bernie Bert Betsy
Beverly Bianca Billy Bobby Bonnie Boris Brady Brett Bridget Bryce Camille Candace Carla Carmen Casey Cassandra
Cecilia Cedric Celeste Chad Chloe Clarence Claudia Clayton Clifford Clyde Cody Corey Courtney Damian Damon
Daphne Darrell Dawn Debbie Derrick Diego Dominic Doris Duane Dustin Edgar Edith Eileen Eli Elijah Ella Elliot
Elsa Erika Ernest Esther Eugene Eve Faith Fiona Floyd Frankie Franklin Gail Garrett Geoffrey Gilbert Gladys
Gregg Guy Harriet Hazel Heidi Herbert Herman Ida Ingrid Isabel Ivy Jared Jasmine Jenna Jermaine Jerome Joanne
Johan Jorge Josephine Kara Karla Kelvin Kenny Kirk Kurt Lena Leroy Lester Lily Lloyd Lorenzo Lori Lucia Lydia
Mabel Malcolm Manuel Marcia Marco Marilyn Maureen Maurice Maxine Melanie Melinda Melvin Mercedes Miguel Miles
Milton Mindy Miranda Miriam Mona Morris Myra Nadia Naomi Natasha Ned Nelson Nigel Noel Olga Otto Pablo Patty
Pedro Peggy Penny Perry Phoebe Priscilla Quentin Ramon Randall Regina Renee Rhonda Ricardo Rita Roland Ronnie
Rosa Rosemary Roxanne Ruben Rudy Rufus Salvador Sergio Shane Sheila Shelby Sherry Sidney Silvia Stacy Stella
Stewart Tamara Tanya Terrence Toby Tyrone Ursula Valerie Vera Vince Violet Vivian Wallace Wilbur Willie Yolanda
Yvonne""".split()

# "~" stands for a space inside an object
OBJECTS = """
backpack badge banana banner basket beanie biscuit boomerang bow brick bun burger burrito cactus cape cassette
cherry cigar clarinet coconut doughnut dumpling fossil frisbee garland goblet hamster harp jewel
jigsaw kazoo key kimono ladybug lamb leash locket lute magnet mango mask medallion microscope monocle muffin
napkin needle nugget parrot peach pear pendant pin pinecone plum poncho popsicle pumpkin rabbit raincoat ribbon
saddle sapling saxophone scooter scroll souvenir sundial taco tambourine telescope tomato truffle turtle tuxedo
vest waffle zucchini bottle~of~juice box~of~crayons bag~of~marbles bowl~of~soup pair~of~sunglasses
pair~of~slippers slice~of~pizza bar~of~chocolate""".split()

# "*" marks nouns that take "is" instead of "are"
NOUNS = {
    "brown": """
hazelnuts, sausages, hiking boots, barstools, log cabins, brownies, chocolate bars, coffee beans, toffee*,
caramel*, leather sofas, sandals, beer bottles, cellos, bison, weasels""",
    "white": """
snowballs, whipped cream*, ping pong balls, paper plates, wedding cakes, lilies, cauliflower*, ambulances,
plaster*, polar foxes, cotton balls, bed sheets""",
    "green": """
lawns, green tea*, jalapenos, shamrocks, army tanks, hedges, mint ice cream*, dollar bills, tree frogs, pine
needles, garden hoses, vines""",
    "gray": """
pebbles, statues, sidewalks, hippos, raccoons, armadillos, boulders, filing cabinets, submarines, possums,
silverware*, trash bins""",
    "yellow": """
bumblebees, rain boots, canola oil*, pollen*, buttercups, macaroni*, lemonade*, rubber gloves, legal pads,
sunflower petals""",
    "black": """
leather jackets, bowler hats, tarantulas, beetles, graphite*, headphones, cauldrons, tar*, soot*, bowties,
vultures, black beans""",
    "red": """
fire alarms, phone booths, hot sauce*, valentines, clown noses, paprika*, brake lights, holly berries, red
peppers""",
    "blue": """
bluebells, navy uniforms, cobalt*, hydrangeas, raindrops, lakes, robin eggs, glaciers""",
    "pink": """
ballet shoes, salmon fillets, azaleas, tutus, raspberry sorbet*, guava*, dragon fruit*, pig snouts""",
    "purple": """
wisteria*, crocuses, pansies, passion fruits, mulberries, grape soda*, beetroot juice*""",
    "orange": """
nectarines, pumpkin pies, kumquats, safety vests, apricot jam*, koi fish, marigolds, orange juice*""",
}


def unseen(task: str, tokenizer, n: int = 1000, seed: int = 101) -> PairBatch:
    public = [wide._rows(task, split) for split in ("train", "validation", "test")]
    if task == "ioi":
        keys = ("subject", "indirect_object", "random_a", "random_b", "random_c")
        known = {v for rows in public for k in keys for v in wide._values(rows, k)} | set(wide.NAMES)
        names = [w for w in NAMES if w not in known and len(tokenizer(" " + w, add_special_tokens=False)["input_ids"]) == 1]
        known = {v for rows in public for v in wide._values(rows, "object")} | {w.replace("~", " ") for w in wide.OBJECTS}
        things = [w for w in (o.replace("~", " ") for o in OBJECTS) if w not in known]
        test = public[2]
        rows = wide.fill(sorted(set(test["template"])), names, things, wide._values(test, "place"), n, seed)
    else:
        known = {wide._stem(row["elements"][0]) for rows in public for row in rows}
        known |= {wide._stem(noun) for noun, *_ in wide.parse(wide.NOUNS)}
        nouns = [x for x in wide.parse(NOUNS) if wide._stem(x[0]) not in known]
        rows = wide.ask(nouns, n, seed, natural=1.0)
    random.Random(seed).shuffle(rows)
    return pairs_from_rows(task, rows, tokenizer)
