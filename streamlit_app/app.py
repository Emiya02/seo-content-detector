"""Streamlit app for SEO Content Quality Analyzer."""
import streamlit as st
from streamlit import spinner
from streamlit_app.parser import scrape_url, clean_html_to_text, extract_body_text, extract_title
from streamlit_app.features import compute_basic_text_features, build_tfidf, parse_embeddings_column
from streamlit_app.scorer import load_model, predict_quality
import pandas as pd
import os


st.set_page_config(page_title='SEO Content Quality Analyzer', layout='centered')

st.title('SEO Content Quality Analyzer')

url_input = st.text_input('Enter a URL to analyze', '')
if st.button('Analyze'):
    if not url_input.strip():
        st.error('Please enter a valid URL')
    else:
        with st.spinner('Fetching and analyzing...'):
            html = scrape_url(url_input)
            if html is None:
                st.error('Failed to fetch URL. Check the URL or network.')
            else:
                title = extract_title(html)
                body = extract_body_text(html)
                feats = compute_basic_text_features(body)
                wc = feats['word_count']
                sc = feats['sentence_count']
                fre = feats['flesch_reading_ease']
                clf = load_model()
                label = predict_quality(clf, wc, sc, fre)
                is_thin = wc < 500
                similar_list = []
                features_csv = 'data/features.csv'
                if os.path.exists(features_csv):
                    df = pd.read_csv(features_csv)
                    # TF-IDF fallback
                    try:
                        from sklearn.feature_extraction.text import TfidfVectorizer
                        corpus = df['body_text'].fillna('').astype(str).tolist() + [body]
                        vect = TfidfVectorizer(max_features=100, stop_words='english')
                        mat = vect.fit_transform(corpus)
                        from sklearn.metrics.pairwise import cosine_similarity
                        sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
                        for i, sim in enumerate(sims):
                            if sim > 0.75:
                                similar_list.append((df['url'].astype(str).iloc[i], float(sim)))
                    except Exception:
                        similar_list = []
                # render results
                st.success('Analysis complete')
                st.write('Title:', title)
                st.write('Word count:', wc)
                st.write('Readability (Flesch Reading Ease):', fre)
                st.write('Quality label:', label)
                st.write('Thin content:', is_thin)
                if similar_list:
                    st.write('Similar pages found:')
                    for u, s in similar_list:
                        st.write(f'- {u} (sim={s:.2f})')
                else:
                    st.write('No similar pages found (threshold 0.75)')
