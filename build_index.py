# code for loading, splitting audio
# and extracting audio features


import os
import librosa
import numpy
import pandas

from audio_features import extract_features

# load audio file
# do everything in audio features
# save in csv file

folder_path = "/Users/Sanjana/Desktop/sanju-summer-project-26/data/music"

features_list = {} # dict, key = filename, value = features

for filename in os.listdir(folder_path):
    if filename.lower().endswith(".mp3"):
        file_path = os.path.join(folder_path, filename)

        try:
            y, sr = librosa.load(file_path, sr=None, mono=True) 

            print("loaded audio file")
            # call the audiofeatures method
            features = extract_features(y, sr)
            features_list[filename] = features
        except Exception as e:
            print(f"Error loading {filename}: {e}")

# write everything into a csv file, data for each chunk
# it stores the data for all the songs, instead of retrieving it one by one and sending it..
# bc it has to compare from each
columns = ["filename", "chunk_index", "tempo", "energy", "brightness", "zero_crossing_rate", "onset_strength"]
columns += [f"spectral_contrast_{i}" for i in range(7)]
columns += [f"chroma_{i}" for i in range(12)]
 
rows = []
for filename, chunk_vectors in features_list.items():
    for chunk_index, vector in enumerate(chunk_vectors):
        rows.append([filename, chunk_index] + list(vector))
 
df = pandas.DataFrame(rows, columns=columns)
df.to_csv("/Users/Sanjana/Desktop/sanju-summer-project-26/data/features-info/audio_features.csv", index=False)







