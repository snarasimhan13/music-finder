# extracted audio features saved here

'''
load song
convert to mono
resample to same sample rate
split into 15 second chunks
extract features from each chunk
return those features
'''


import numpy
import librosa



# audio_path_name = "adela.mp3"

# y, sr = load_audio(audio_path_name)

def extract_features(y, sr):
    # split into 15 second chunks
    chunk_len = 15
    samples_per_chunk = chunk_len * sr # ***** do i need this for  later?

    split_inds = numpy.arange(samples_per_chunk, len(y), samples_per_chunk) 
    chunks = numpy.split(y, split_inds)

    all_features = []
    # *** skips last chunk, do we wanna do that?
    for chunk in chunks:
        if (len(chunk) < sr):
            continue

    # extract features!

        onset_env = librosa.onset.onset_strength(y=chunk, sr=sr)
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)[0]


        energy = numpy.mean(librosa.feature.rms(y=chunk)) # avg of audio amplitude (root mean square)
        brightness = numpy.mean(librosa.feature.spectral_centroid(y=chunk, sr=sr)) # freq of audio *****
        zero_crossing_rate = numpy.mean(librosa.feature.zero_crossing_rate(y=chunk)) # detects diff in waves, beats + voices 
        spectral_contrast = librosa.feature.spectral_contrast(y=chunk, sr=sr) # texture, avg this
        chroma = librosa.feature.chroma_stft(y=chunk, sr=sr) # pitch class information, avg this
        onset_strength = numpy.mean(onset_env) # sudden increase in energy, start of a note

        spectral_contrast_avg = numpy.mean(spectral_contrast, axis=1)
        chroma_avg = numpy.mean(chroma, axis=1)

        chunk_vector = [tempo, energy, brightness, zero_crossing_rate, onset_strength]
        chunk_vector.extend(spectral_contrast_avg)
        chunk_vector.extend(chroma_avg)

        all_features.append(chunk_vector)


    return all_features




def test_extract_features():
    audio_path_name = "/Users/Sanjana/Desktop/sanju-summer-project-26/data/music/test-folder/george-harrison.mp3"
    y, sr = librosa.load(audio_path_name, sr=None, mono=True)
    features = extract_features(y, sr)

    # PRINTING ALL THE CHUNK FEATURE VALUES
    for feature in features:
        continue
        print(feature)

    # PRINTING MEAN/MAX/MIN/NONZERO VALUES OF EACH FEATURE FOR EACH CHUNK
    for chunk_index, feature_vector in enumerate(features):
        # print(f"--- chunk {chunk_index} ---") UNCOMMENT
        for name, arr in [("energy", feature_vector[1]), ("brightness", feature_vector[2]), ("zcr", feature_vector[3]), ("onset", feature_vector[4])]:
            arr = numpy.array(arr).flatten()
            # print(name, "mean:", arr.mean(), "max:", arr.max(), "min:", arr.min(), "nonzero:", numpy.count_nonzero(arr), "/", len(arr))
            # UNCOMMENT
    # print(len(features), "chunks extracted") UNCOMMENT

# test_extract_features()


