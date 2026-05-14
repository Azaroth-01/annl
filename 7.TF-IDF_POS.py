# --- Cell 1: Setup and NLP Preprocessing ---
# This cell handles NLTK downloads and the core cleaning steps: 
# Tokenization, Stopword Removal, Stemming, Lemmatization, and POS Tagging.

import nltk
import re
import pandas as pd
import math
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# 1. Download required NLTK packages
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

# 2. Tokenization
text = """Tokenization is the first step in text analytics.
The process of breaking down a text paragraph into smaller chunks
such as words or sentences is called Tokenization."""

print("--- Tokenization ---")
print("Sentence Tokenization:\n", sent_tokenize(text))
print("\nWord Tokenization:\n", word_tokenize(text))

# 3. Removing Punctuation and Stopwords
stop_words = set(stopwords.words("english"))
text2 = "How to remove stop words with NLTK library in Python?"

text2_cleaned = re.sub('[^a-zA-Z]', ' ', text2)
tokens = word_tokenize(text2_cleaned.lower())
filtered_text = [w for w in tokens if w not in stop_words]

print("\n--- Stopword Removal ---")
print("Original Tokens:", tokens)
print("Filtered Tokens:", filtered_text)

# 4. Stemming
ps = PorterStemmer()
e_words = ["wait", "waiting", "waited", "waits"]
print("\n--- Stemming ---")
for w in e_words:
    print(f"{w} -> {ps.stem(w)}")

# 5. Lemmatization
wordnet_lemmatizer = WordNetLemmatizer()
text3 = "studies studying cries cry"
tokenization_lem = word_tokenize(text3)
print("\n--- Lemmatization ---")
for w in tokenization_lem:
    print(f"Lemma for {w} is {wordnet_lemmatizer.lemmatize(w, pos='v')}")

# 6. POS Tagging
data = "The pink sweater fit her perfectly"
words_pos = word_tokenize(data)
print("\n--- POS Tagging ---")
print(nltk.pos_tag(words_pos))


# --- Cell 2: Document Vectorization (TF-IDF) ---
# This cell creates a mathematical representation of documents using
# Term Frequency (TF) and Inverse Document Frequency (IDF).

# 1. Initialize the Documents
documentA = 'Jupiter is the largest Planet'
documentB = 'Mars is the fourth planet from the Sun'

# 2. Create Bag of Words
bagOfWordsA = documentA.split(' ')
bagOfWordsB = documentB.split(' ')
uniqueWords = set(bagOfWordsA).union(set(bagOfWordsB))

# 3. Create word count dictionaries
def get_word_counts(bag, vocabulary):
    counts = dict.fromkeys(vocabulary, 0)
    for word in bag:
        counts[word] += 1
    return counts

numOfWordsA = get_word_counts(bagOfWordsA, uniqueWords)
numOfWordsB = get_word_counts(bagOfWordsB, uniqueWords)

# 4. Compute Term Frequency (TF)
def computeTF(wordDict, bagOfWords):
    tfDict = {}
    bagOfWordsCount = len(bagOfWords)
    for word, count in wordDict.items():
        tfDict[word] = count / float(bagOfWordsCount)
    return tfDict

tfA = computeTF(numOfWordsA, bagOfWordsA)
tfB = computeTF(numOfWordsB, bagOfWordsB)

# 5. Compute Inverse Document Frequency (IDF)
def computeIDF(documents):
    N = len(documents)
    idfDict = dict.fromkeys(documents[0].keys(), 0)
    for document in documents:
        for word, val in document.items():
            if val > 0:
                idfDict[word] += 1
    
    for word, val in idfDict.items():
        idfDict[word] = math.log10(N / float(val))
    return idfDict

idfs = computeIDF([numOfWordsA, numOfWordsB])

# 6. Compute TF-IDF
def computeTFIDF(tfBagOfWords, idfs):
    tfidf = {}
    for word, val in tfBagOfWords.items():
        tfidf[word] = val * idfs[word]
    return tfidf

tfidfA = computeTFIDF(tfA, idfs)
tfidfB = computeTFIDF(tfB, idfs)

# 7. Visualization
print("--- TF-IDF Matrix (Documents vs. Vocabulary) ---")
tfidf_matrix = pd.DataFrame([tfidfA, tfidfB])
display(tfidf_matrix)
