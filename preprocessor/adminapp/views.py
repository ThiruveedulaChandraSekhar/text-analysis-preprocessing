from django.shortcuts import render
import nltk
import string
from nltk.corpus import movie_reviews, stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# Download required NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')
nltk.download('movie_reviews')

def custom_preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stopwords.words('english')]

    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    stemmed = [stemmer.stem(word) for word in tokens]
    lemmatized = [lemmatizer.lemmatize(word) for word in tokens]
    pos_tags = pos_tag(tokens)

    return {
        'original_tokens': tokens,
        'stemmed_tokens': stemmed,
        'lemmatized_tokens': lemmatized,
        'pos_tags': pos_tags,
        'clean_text': " ".join(lemmatized)
    }

def train_model_with_movie_reviews():
    docs = []
    labels = []
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            words = movie_reviews.raw(fileid)
            docs.append(words)
            labels.append(1 if category == 'pos' else 0)

    X_train, X_test, y_train, y_test = train_test_split(docs, labels, test_size=0.3, random_state=42)

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train_vec, y_train)

    y_train_pred = model.predict(X_train_vec)
    y_test_pred = model.predict(X_test_vec)

    scores = {
        'train_accuracy': accuracy_score(y_train, y_train_pred)*100,
        'test_accuracy': accuracy_score(y_test, y_test_pred)*100,
        'precision': precision_score(y_test, y_test_pred)*100,
        'recall': recall_score(y_test, y_test_pred)*100,
        'f1': f1_score(y_test, y_test_pred)*100
    }

    return model, vectorizer, scores

# Train once at server start
MODEL, VECTORIZER, TRAINING_SCORES = train_model_with_movie_reviews()

def home_page_call(request):
    user_input = ''
    processed_data = {}
    prediction = None

    if request.method == 'POST':
        user_input = request.POST.get('user_input', '')
        if user_input.strip():
            processed_data = custom_preprocess(user_input)
            clean_text = processed_data['clean_text']
            input_vec = VECTORIZER.transform([clean_text])
            pred = MODEL.predict(input_vec)[0]
            prediction = "Positive" if pred == 1 else "Negative"

    return render(request, 'adminapp/home.html', {
        'user_input': user_input,
        'processed_data': processed_data,
        'training_scores': TRAINING_SCORES,
        'prediction': prediction
    })
