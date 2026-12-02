import bm25s
import Stemmer




strings = ['check this here ? wow that man is strong a are of and what playing']

en_stem = Stemmer.Stemmer("english")
tokenized = bm25s.tokenize(strings, stemmer=en_stem)
print(tokenized)
