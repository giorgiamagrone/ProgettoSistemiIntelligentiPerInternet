import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
stop_words.update(['rt', 'amp', 'im', 'u', 'ur', 'dont', 'cant', 'like', 'just', 'get', 'got'])

path = kagglehub.dataset_download("kazanova/sentiment140")
csv_file = os.path.join(path, "training.1600000.processed.noemoticon.csv")

cols = ['target', 'id', 'date', 'flag', 'user', 'text']
df_raw = pd.read_csv(csv_file, encoding='latin-1', names=cols, header=None, nrows=1000000)

def clean_tweet_advanced(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE) # Rimuovi link
    text = re.sub(r'\@\w+|\#', '', text) # Rimuovi menzioni e hashtag
    text = re.sub(r'[^\w\s]', '', text) # Rimuovi punteggiatura
    
    words = text.split()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(cleaned_words)

terms_twilight = ['twilight', 'edward cullen', 'pattinson', 'new moon', 'bella swan']
terms_potter = ['harry potter', 'hogwarts', 'dumbledore', 'hermione', 'voldemort']

df_twilight = df_raw[df_raw['text'].str.contains('|'.join(terms_twilight), case=False)].sample(n=500, random_state=42)
df_potter = df_raw[df_raw['text'].str.contains('|'.join(terms_potter), case=False)].sample(n=500, random_state=42)

print(f"Campione analizzato: {len(df_twilight)} Twilight vs {len(df_potter)} Harry Potter.")

df_final = pd.concat([df_twilight, df_potter]).reset_index(drop=True)

def get_topic(text):
    t = str(text).lower()
    if any(x in t for x in terms_twilight): return 'Twilight'
    return 'Harry Potter'

df_final['topic'] = df_final['text'].apply(get_topic)
df_final['clean_text'] = df_final['text'].apply(clean_tweet_advanced)

analyzer = SentimentIntensityAnalyzer()
df_final['sentiment'] = df_final['text'].apply(lambda x: analyzer.polarity_scores(str(x))['compound'])

df_grouped = df_final.groupby(['user', 'topic']).agg({
    'clean_text': ' '.join,
    'text': ' | '.join,
    'sentiment': 'mean'
}).reset_index()

vectorizer = TfidfVectorizer(min_df=2)
matrix = vectorizer.fit_transform(df_grouped['clean_text']) 
cosine_sim = cosine_similarity(matrix, matrix)

G = nx.Graph()

for i, row in df_grouped.iterrows():
    G.add_node(
        row['user'],
        topic=row['topic'],
        sentiment=float(row['sentiment']),
        label=row['user'],
        text=str(row['text'])
    )

threshold_global = 0.20
rows, cols_idxs = np.where(cosine_sim > threshold_global)

for r, c in zip(rows, cols_idxs):
    if r < c:
        user_a = df_grouped.iloc[r]['user']
        user_b = df_grouped.iloc[c]['user']
        G.add_edge(user_a, user_b, weight=cosine_sim[r][c])

pagerank_global = nx.pagerank(G)
nx.set_node_attributes(G, pagerank_global, 'pagerank')

nx.write_gexf(G, "echo_chamber_scientific.gexf")
print("Esportato: echo_chamber_scientific.gexf")

def analyze_subgraph(topic_name, filename, threshold=0.15):
    df_sub = df_grouped[df_grouped['topic'] == topic_name].reset_index(drop=True)
    if len(df_sub) == 0: return

    tfidf_sub = TfidfVectorizer()
    matrix_sub = tfidf_sub.fit_transform(df_sub['clean_text'])
    cosine_sim_sub = cosine_similarity(matrix_sub, matrix_sub)

    G_sub = nx.Graph()
    for i, row in df_sub.iterrows():
        G_sub.add_node(
            row['user'], 
            label=row['user'], 
            text=row['text'],
            sentiment=float(row['sentiment'])
        )

    rows_sub, cols_sub = np.where(cosine_sim_sub > threshold)
    for r, c in zip(rows_sub, cols_sub):
        if r < c:
            G_sub.add_edge(df_sub.iloc[r]['user'], df_sub.iloc[c]['user'], weight=cosine_sim_sub[r][c])

    pagerank_sub = nx.pagerank(G_sub)
    nx.set_node_attributes(G_sub, pagerank_sub, 'pagerank')
    nx.write_gexf(G_sub, filename)
    
    pr_values = [pagerank_sub[node] for node in G_sub.nodes()]
    sentiment_intensity = [abs(G_sub.nodes[node]['sentiment']) for node in G_sub.nodes()]
    
    if len(pr_values) > 1:
        corr, p_val = pearsonr(pr_values, sentiment_intensity)
        print(f"\n--- Analisi {topic_name} ---")
        print(f"Nodi: {len(G_sub.nodes())}, Archi: {len(G_sub.edges())}")
        print(f"Correlazione tra Centralità e Intensità Emotiva: {corr:.3f} (p-value: {p_val:.3f})")
    
    print(f"Salvato: {filename}")

analyze_subgraph("Twilight", "twilight_only.gexf", threshold=0.15)
analyze_subgraph("Harry Potter", "potter_only.gexf", threshold=0.15)

