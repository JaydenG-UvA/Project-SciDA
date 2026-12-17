import re

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def cluster_by_length(texts, lengths=(50, 100, 200, None), n_clusters=2,
                      true_labels=None, random_state=42):
    """Cluster raw text strings after truncating them to different word counts.

    lengths: word counts to try; None means the full text.
    Only texts with at least max(numeric lengths) words are used, so every
    length is compared on the same set of texts.

    Returns {length: {"indices", "clusters", "word_counts", "ari"}}.
    "indices" are positions in `texts`. "ari" is None without true_labels
    (1.0 = clusters match the labels, about 0 = chance).
    """
    texts = list(texts)
    lengths = list(lengths)
    if not lengths or any(
        n is not None and (not isinstance(n, int) or isinstance(n, bool) or n < 1)
        for n in lengths
    ):
        raise ValueError("lengths must contain positive integers or None")
    if true_labels is not None:
        true_labels = list(true_labels)
        if len(true_labels) != len(texts):
            raise ValueError("true_labels and texts must be the same length")

    tokens = [tokenize(t) for t in texts]
    min_words = max((n for n in lengths if n is not None), default=1)
    indices = [i for i, t in enumerate(tokens) if len(t) >= min_words]
    if n_clusters < 2 or len(indices) < n_clusters:
        raise ValueError(
            f"need n_clusters >= 2 and at least that many texts with "
            f">= {min_words} words (found {len(indices)})"
        )

    results = {}
    for n in lengths:
        docs = [tokens[i][:n] for i in indices]  # [:None] keeps everything

        # Documents are already token lists. L2 normalisation (the default)
        # stops longer texts from dominating through sheer size.
        matrix = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True).fit_transform(docs)

        n_components = min(100, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if n_components >= 2:
            svd = TruncatedSVD(n_components=n_components, random_state=random_state)
            matrix = normalize(svd.fit_transform(matrix))

        clusters = KMeans(n_clusters=n_clusters, n_init=10,
                          random_state=random_state).fit_predict(matrix)

        ari = None
        if true_labels is not None:
            ari = adjusted_rand_score([true_labels[i] for i in indices], clusters)

        results[n] = {
            "indices": indices,
            "clusters": clusters.tolist(),
            "word_counts": [len(d) for d in docs],
            "ari": ari,
        }
    return results
