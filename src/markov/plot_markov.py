"""Draw the Markov model as a word network: circle size = how common the word is,
line style = how strong that one transition is (solid = common, dotted = rare).
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from markov import DEFAULT_SEED, load_text, ngram_conditional_frequencies, ngram_frequencies, tokenize

DEFAULT_TOP_WORDS = 15  # only the most common words get a circle, otherwise the graph is unreadable
DEFAULT_EDGES_PER_WORD = 3  # only each word's most common next-words get a line
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent.parent / "figures" / "markov_graph.png"


def build_word_graph(tokens, top_words=DEFAULT_TOP_WORDS, edges_per_word=DEFAULT_EDGES_PER_WORD):
    word_counts = ngram_frequencies(tokens, 1)
    ranked_words = [w for w, _ in sorted(word_counts.items(), key=lambda kv: kv[1], reverse=True)[:top_words]]
    top = set(ranked_words)

    graph = nx.DiGraph()
    for word in ranked_words:  # insertion order = most common first, so the layout can use it
        graph.add_node(word, count=word_counts[word])

    transitions = ngram_conditional_frequencies(tokens, 1)
    for (word,), next_counts in transitions.items():
        if word not in top:
            continue
        ranked = sorted(next_counts.items(), key=lambda kv: kv[1], reverse=True)[:edges_per_word]
        for next_word, count in ranked:
            if next_word in top:
                graph.add_edge(word, next_word, weight=count)
    return graph


def edge_style(weight, distinct_weights_sorted):
    """Three line styles by how strong the transition is, ranked by distinct weight value
    (not by how many edges share it, so one dominant weight doesn't swallow the other tiers)."""
    spread = len(distinct_weights_sorted) - 1
    rank = distinct_weights_sorted.index(weight) / spread if spread else 0
    if rank >= 2 / 3:
        return "solid", 2.2  # strongest link
    if rank < 1 / 3:
        return "dotted", 1.0  # weakest link
    return "solid", 0.8  # the "thin solid" middle tier


def plot_word_graph(graph, path=DEFAULT_OUTPUT, seed=DEFAULT_SEED):
    distinct_weights_sorted = sorted({d["weight"] for _, _, d in graph.edges(data=True)})

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(graph, seed=seed, k=1.2 / math.sqrt(max(graph.number_of_nodes(), 1)))
    sizes = [300 + 60 * graph.nodes[n]["count"] for n in graph.nodes]  # sqrt-ish growth, avoids overlap
    nx.draw_networkx_nodes(graph, pos, node_size=sizes, node_color="#88bde6")
    nx.draw_networkx_labels(graph, pos, font_size=9)

    for u, v, data in graph.edges(data=True):
        style, width = edge_style(data["weight"], distinct_weights_sorted)
        nx.draw_networkx_edges(graph, pos, edgelist=[(u, v)], style=style, width=width,
                                connectionstyle="arc3,rad=0.1", arrowsize=10)

    plt.title("word transitions\ncircle size = how common the word is, line style = link strength",
              fontsize=11)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the Markov word-transition network.")
    parser.add_argument("text_file", nargs="?", default=None)
    parser.add_argument("--top-words", type=int, default=DEFAULT_TOP_WORDS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    text = (open(args.text_file, encoding="utf-8").read() if args.text_file
            else load_text("shakespeare.txt") + " " + load_text("corporate_email.txt"))

    graph = build_word_graph(tokenize(text), top_words=args.top_words)
    plot_word_graph(graph, path=args.output)
