"""How few connections does GPT-2 need?  The referee of the open challenge: README.md has the rules.

    python challenge/referee.py you/your-circuit

A circuit passes if each of the ten sentences below keeps 80% to 120% of what the whole model does.  Then the number of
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


def prompts(m, sentences, couples, kind=None):
    """The first sentence with the first couple, the second with the second, and so on, each with the names in both orders.

    The name that is said only once is the answer.  In the counterfactual prompt, the other name is said twice.
    """
    rows = [(s, x, y, a, b) for s, (a, b) in zip(sentences, couples) for x, y in ((a, b), (b, a))]
    return m.pair(
        clean=[s.format(x, y, a) for s, x, y, a, _ in rows],
        corrupt=[s.format(x, y, b) for s, x, y, _, b in rows],
        answer=[" " + b for *_, b in rows],
        foil=[" " + a for *_, a, _ in rows],
        kind=None if kind is None else [k for k in kind for _ in range(2)],
    )


def score(m, circuit):
    """How much of the effect is left in each sentence."""
    couples = list(zip(NAMES, NAMES[1:] + NAMES[:1]))
    return {s: m.measure(circuit, prompts(m, [s] * len(couples), couples)).faithfulness for s in SENTENCES}


def report(m, circuit):
    """Print what is left in each sentence, and whether the circuit passes."""
    kept = score(m, circuit)
    good = {sentence: 0.8 <= share <= 1.2 for sentence, share in kept.items()}
    for sentence, share in kept.items():
        print(f"{share:5.0%} {'ok ' if good[sentence] else 'NO '} {sentence}")
    print(f"{len(circuit):,} connections: the circuit {'passes' if all(good.values()) else 'does not pass'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    report(cw.load("openai-community/gpt2"), cw.Circuit.load(*sys.argv[1:3]))
