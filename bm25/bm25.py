import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """
    Returns a NumPy array with one score per document.
    """
    # Write code here
    pass
    import math
from collections import Counter
import numpy as np

def bm25_score(
    query_tokens: list[str],
    docs: list[list[str]],
    k1: float = 1.2,
    b: float = 0.75
) -> np.ndarray:
    num_docs = len(docs)
    if num_docs == 0:
        return np.array([], dtype=np.float64)

    # 1. Compute document lengths and average document length
    doc_lengths = np.array([len(doc) for doc in docs], dtype=np.float64)
    avgdl = np.mean(doc_lengths) if num_docs > 0 else 0.0
    if avgdl == 0.0:
        return np.zeros(num_docs, dtype=np.float64)

    # 2. Build per-document term frequencies and corpus-wide document frequencies
    term_freqs = []
    doc_freqs = Counter()
    for doc in docs:
        counts = Counter(doc)
        term_freqs.append(counts)
        doc_freqs.update(counts.keys())

    # 3. Accumulate BM25 scores for unique query terms
    scores = np.zeros(num_docs, dtype=np.float64)
    length_norm = 1.0 - b + b * (doc_lengths / avgdl)

    for term in set(query_tokens):
        df = doc_freqs[term]
        if df == 0:
            continue

        idf = math.log(((num_docs - df + 0.5) / (df + 0.5)) + 1.0)
        tf = np.array([counts[term] for counts in term_freqs], dtype=np.float64)

        numerator = tf * (k1 + 1.0)
        denominator = tf + k1 * length_norm
        scores += idf * (numerator / denominator)

    return scores
    