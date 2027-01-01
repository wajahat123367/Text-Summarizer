# Extractive Text Summarization (NLP Project)
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(sentence):
    """Tokenize, lowercase, remove stopwords/punctuation and lemmatize."""
    words = word_tokenize(sentence.lower())
    return [lemmatizer.lemmatize(w) for w in words if w.isalnum() and w not in STOP_WORDS]

def summarize(text, num_sentences=3):
    """Pick the highest scoring sentences, keeping their original order."""
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text
    # TF-IDF: each sentence is treated as one document
    matrix = TfidfVectorizer(analyzer=preprocess).fit_transform(sentences)
    # Sentence score = average weight of its words, short sentences penalised
    scores = [row.sum() / max(row.nnz, 1) * min(row.nnz / 8, 1) for row in matrix]
    best = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[:num_sentences]
    return " ".join(sentences[i] for i in sorted(best))

SAMPLE = ("Natural Language Processing is a field of artificial intelligence that helps computers understand human language. "
 "It is used in search engines, translation tools and chatbots. "
 "Every day, people produce a huge amount of text in emails, news and social media. "
 "Reading all of this text takes a lot of time. "
 "Text summarization solves this problem by producing a short version of a long document. "
 "Extractive summarization selects the most important sentences from the original text. "
 "Abstractive summarization writes new sentences, which is more difficult. "
 "My friend likes tea in the morning. "
 "A good summary saves time and keeps the main information of the document.")

if __name__ == "__main__":
    text = input("Paste text (or press Enter for sample): ").strip() or SAMPLE
    raw = input("Number of sentences in summary [3]: ").strip()
    n = int(raw) if raw.isdigit() and int(raw) > 0 else 3
    result = summarize(text, n)
    print("\nSUMMARY:\n" + result)
    print(f"\nOriginal words: {len(text.split())} | Summary words: {len(result.split())}")