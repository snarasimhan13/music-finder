# search_similar.py

# load csv file
# compare that chunk to chunks of other songs. 
# return top 5 most similar chunks
# print

# calculating similarity
# scale all features using standardscaler from sklearn
# compare query chunk to every other chunk using cosine similarity
# sort by similarity score and return top 5 most similar chunks

import numpy
import pandas
import sklearn.preprocessing
import sklearn.metrics.pairwise


csv_path = "/Users/Sanjana/Desktop/sanju-summer-project-26/data/features-info/audio_features.csv"

try:
    df = pandas.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: CSV file not found at {csv_path}")
    exit(1)

# everything except song_id and chunk_index
feature_cols = [c for c in df.columns if c not in ['filename', 'chunk_index']]

# connects each song/chunk to each vector
chunk_labels = list(zip(df["filename"], df["chunk_index"]))


# scale the data
scaler = sklearn.preprocessing.StandardScaler()
chunk_vectors = scaler.fit_transform(df[feature_cols])

similarity_matrix = sklearn.metrics.pairwise.cosine_similarity(chunk_vectors)

print("chunk_vectors shape:", chunk_vectors.shape)
print("similarity_matrix shape:", similarity_matrix.shape)



def top_similar_chunks(query_index, top_k=5):
    """
    given the index of a query chunk (a row in chunk_vectors/chunk_labels),
    return the top_k most similar chunks that come from a DIFFERENT song.
    """
    query_filename = chunk_labels[query_index][0]
    scores = similarity_matrix[query_index].copy()  # one row = similarity of query vs every chunk
 
    for i, (filename, chunk_index) in enumerate(chunk_labels):
        if filename == query_filename:
            scores[i] = -numpy.inf  # exclude same-song chunks (including itself) from ranking
 
    # argsort sorts ascending, so take the last top_k and reverse for highest-first
    best_indices = numpy.argsort(scores)[-top_k:][::-1]
 
    results = []
    for i in best_indices:
        results.append((chunk_labels[i], scores[i]))
    return results



def print_top_similar_chunks():

    query_filename = input("Enter the filename that you would like to find similar songs for: ")
    query_chunk_index = int(input(f"Choose between chunks 0 to {len(df[df['filename'] == query_filename]) - 1}: "))
    
    query_index = chunk_labels.index((query_filename, query_chunk_index))

    print(f"query chunk: {chunk_labels[query_index]}")
    print(f"top matches (from a different song):")
    
    for label, score in top_similar_chunks(query_index, top_k=5):
        print(label, score)

print_top_similar_chunks()