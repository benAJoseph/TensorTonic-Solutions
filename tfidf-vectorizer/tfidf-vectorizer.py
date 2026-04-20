import numpy as np
from collections import Counter
import math

def tfidf_vectorizer(documents):
    """
    Build TF-IDF matrix from a list of text documents.
    Returns tuple of (tfidf_matrix, vocabulary).
    """
    # 1. Tokenization and building vocabulary
    tokenized_docs = [doc.lower().split() for doc in documents]
    vocab = sorted(list(set(term for doc in tokenized_docs for term in doc)))
    word_to_idx = {term: i for i, term in enumerate(vocab)}
    
    N = len(documents)
    V = len(vocab)
    
    # 2. Calculate Document Frequency (DF)
    # df[term] = number of documents containing the term
    df = Counter()
    for doc in tokenized_docs:
        for term in set(doc):
            df[term] += 1
            
    # 3. Calculate IDF for each term
    # idf = log(N / df)
    idf = {term: math.log(N / count) for term, count in df.items()}
    
    # 4. Create TF-IDF matrix
    tfidf_matrix = np.zeros((N, V))
    
    for i, doc in enumerate(tokenized_docs):
        # Calculate Term Frequency (TF) for this document
        # tf = count(t, d) / total terms in d
        doc_count = Counter(doc)
        total_terms = len(doc)
        
        for term, count in doc_count.items():
            tf = count / total_terms
            tfidf_matrix[i, word_to_idx[term]] = tf * idf[term]
            
    return tfidf_matrix, vocab