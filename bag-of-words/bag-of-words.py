import numpy as np

def bag_of_words_vector(tokens, vocab):
    """
    Returns: np.ndarray of shape (len(vocab),), dtype=int
    """
    # Create a vector of zeros with length equal to the vocabulary size
    vector = np.zeros(len(vocab), dtype=int)
    
    # Create a mapping of word to index for O(1) lookup
    vocab_to_index = {word: i for i, word in enumerate(vocab)}
    
    # Increment the count for each token that exists in our vocabulary
    for token in tokens:
        if token in vocab_to_index:
            index = vocab_to_index[token]
            vector[index] += 1
            
    return vector