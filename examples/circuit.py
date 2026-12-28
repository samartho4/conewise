"""Which connections make a model choose between "is" and "are"?

    python examples/circuit.py                                        GPT-2: about a minute on a laptop CPU
    python examples/circuit.py NousResearch/Meta-Llama-3.1-8B cuda    Llama 3.1 8B: four minutes on a GPU with 24 GB

The second line keeps the model in main memory, about 16 GB, and searches on the GPU.
"""

import sys

import conewise as cw

name = sys.argv[1] if len(sys.argv) > 1 else "openai-community/gpt2"
device = sys.argv[2] if len(sys.argv) > 2 else None

nouns = ["key", "book", "car", "dog", "boy", "girl", "house", "picture", "letter", "student", "tree", "teacher"]
places = ["near the window", "behind the door", "next to the table", "by the river"]

# Every prompt gets a twin that differs in one thing only: whether the noun is singular or plural.
one = [f"The {noun} {place}" for noun in nouns for place in places]
many = [f"The {noun}s {place}" for noun in nouns for place in places]
n = len(one)

m = cw.load(name)
pair = m.pair(
    clean=one + many,
    corrupt=many + one,
    answer=[" is"] * n + [" are"] * n,
    foil=[" are"] * n + [" is"] * n,
)

# Keep 1% of the connections (GPT-2 has 32,491).  All others carry what they carry on the twin prompt.
# With a device, the model stays in main memory and only the search runs there.
circuit = m.circuit(pair, size=0.01, device=device, progress=print)
print(circuit)

with open("circuit.html", "w") as f:
    f.write(circuit.to_html())  # which heads take part
with open("circuit.dot", "w") as f:
    f.write(circuit.to_dot())  # dot -Tsvg circuit.dot -o circuit.svg
