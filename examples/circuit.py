"""Which connections make GPT-2 choose between "is" and "are"?  Takes a minute or two on a laptop CPU."""

import conewise as cw

nouns = ["key", "book", "car", "dog", "boy", "girl", "house", "picture", "letter", "student", "tree", "teacher"]
places = ["near the window", "behind the door", "next to the table", "by the river"]

# Every prompt gets a twin that differs in one thing only: whether the noun is singular or plural.
one = [f"The {noun} {place}" for noun in nouns for place in places]
many = [f"The {noun}s {place}" for noun in nouns for place in places]
n = len(one)

m = cw.load("openai-community/gpt2")
pair = m.pair(
    clean=one + many,
    corrupt=many + one,
    answer=[" is"] * n + [" are"] * n,
    foil=[" are"] * n + [" is"] * n,
)

# Keep 1% of the 32,491 connections.  All others carry what they carry on the twin prompt.
circuit = m.circuit(pair, size=0.01, progress=print)
print(circuit)

with open("circuit.html", "w") as f:
    f.write(circuit.to_html())  # which heads take part
with open("circuit.dot", "w") as f:
    f.write(circuit.to_dot())  # dot -Tsvg circuit.dot -o circuit.svg
