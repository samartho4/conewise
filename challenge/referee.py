"""How few connections does GPT-2 need?  The referee of the open challenge: README.md has the rules.

    python challenge/referee.py you/your-circuit

A circuit passes if each of the ten sentences below keeps 90% to 110% of what the whole model does.  Then the number of
connections counts, and fewer are better.  Please do not search on these sentences or these names.
"""

import sys

import conewise as cw

SENTENCES = [
    "When {} and {} went to the store, {} gave a drink to",
    "After {} and {} sat down in the garden, {} told a story to",
    "Yesterday {} and {} met at the station, and {} gave a book to",
    "While {} and {} were cleaning the kitchen, {} handed a towel to",
    "Because {} and {} were hungry, {} offered some bread to",
    "On the way home, {} and {} found a wallet, and {} showed it to",
    "The teacher asked {} and {} to work together, so {} sent a message to",
    "Once {} and {} had finished the game, {} threw the ball to",
    "At the beach, {} and {} built a castle, and {} gave the shovel to",
    "In the old days, {} and {} ran a farm, until {} sold the horses to",
]
NAMES = ["Anna", "Paul", "Laura", "Kevin", "Sarah", "Mark", "Emma", "Peter", "Alice", "Tom", "Maria", "Simon"]


def prompts(m, sentences, couples):
    """Every sentence with every couple, in both orders.  The name that is said only once is the answer.

    In the second prompt of each pair, the other name is said twice, and the answer changes.
    """
    orders = [(x, y, giver, taker) for giver, taker in couples for x, y in ((giver, taker), (taker, giver))]
    rows = [(s, *order) for s in sentences for order in orders]
    return m.pair(
        clean=[s.format(x, y, giver) for s, x, y, giver, _ in rows],
        corrupt=[s.format(x, y, taker) for s, x, y, _, taker in rows],
        answer=[" " + taker for *_, taker in rows],
        foil=[" " + giver for *_, giver, _ in rows],
        kind=[s for s, *_ in rows],
    )


def score(m, circuit):
    """How much of the effect is left in each sentence."""
    couples = list(zip(NAMES, NAMES[1:] + NAMES[:1]))
    return {s: m.measure(circuit, prompts(m, [s], couples)).faithfulness for s in SENTENCES}


def report(m, circuit):
    """Print the scores, and say whether the circuit passes."""
    kept = score(m, circuit)
    for sentence, share in kept.items():
        print(f"{share:5.0%} {'ok ' if 0.9 <= share <= 1.1 else 'NO '} {sentence}")
    passed = all(0.9 <= share <= 1.1 for share in kept.values())
    print(f"{len(circuit):,} connections: {'the circuit passes' if passed else 'the circuit does not pass'}")
    return passed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(not report(cw.load("openai-community/gpt2"), cw.Circuit.load(*sys.argv[1:3])))
