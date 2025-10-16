# recommender_engine_oop.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import streamlit as st


# ---------- Base Class for All Recommenders ----------
class BaseRecommender:
    def __init__(self, movies_df=None):
        self.movies_df = movies_df

    def preprocess_data(self, df):
        """Default preprocessing (can be overridden)"""
        df['genres'] = df['genres'].fillna('Unknown')
        df['director_name'] = df['director_name'].fillna('Unknown Director')
        for actor_col in ['actor_1_name', 'actor_2_name', 'actor_3_name']:
            df[actor_col] = df[actor_col].fillna('Unknown Actor')
        df['imdb_score'] = df['imdb_score'].fillna(df['imdb_score'].mean())
        df['duration'] = df['duration'].fillna(df['duration'].mean())
        df['movie_title'] = df['movie_title'].str.strip()

        # Combine features for content-based
        df['content_features'] = (
            df['genres'].astype(str) + ' ' +
            df['director_name'].astype(str) + ' ' +
            df['actor_1_name'].astype(str) + ' ' +
            df['actor_2_name'].astype(str) + ' ' +
            df['actor_3_name'].astype(str)
        )

        self.movies_df = df.reset_index(drop=True)
        return self.movies_df

    def recommend(self, *args, **kwargs):
        """To be implemented in subclass"""
        raise NotImplementedError("Subclasses must implement this method.")


# ---------- Content-Based Filtering ----------
class ContentBasedRecommender(BaseRecommender):
    def __init__(self, movies_df=None):
        super().__init__(movies_df)
        self.tfidf_vectorizer = None
        self.content_similarity = None

    @st.cache_data
    def build_similarity(_self):
        """Compute TF-IDF and cosine similarity"""
        tfidf = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        matrix = tfidf.fit_transform(_self.movies_df['content_features'])
        _self.content_similarity = cosine_similarity(matrix)
        _self.tfidf_vectorizer = tfidf
        return _self.content_similarity

    def recommend(self, movie_title, n_recommendations=10):
        """Return similar movies"""
        try:
            matches = self.movies_df[
                self.movies_df['movie_title'].str.contains(movie_title, case=False, na=False)
            ]
            if matches.empty:
                return None, f"No movie found for '{movie_title}'"

            idx = matches.index[0]
            sim_scores = list(enumerate(self.content_similarity[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

            top_indices = [i[0] for i in sim_scores[1:n_recommendations + 1]]
            recs = self.movies_df.iloc[top_indices].copy()
            recs['similarity_score'] = [i[1] for i in sim_scores[1:n_recommendations + 1]]

            return recs, None
        except Exception as e:
            return None, str(e)


# ---------- Collaborative Filtering ----------
class CollaborativeRecommender(BaseRecommender):
    def __init__(self, movies_df=None, n_users=1000):
        super().__init__(movies_df)
        self.n_users = n_users
        self.user_item_matrix = None
        self.user_factors = None
        self.item_factors = None
        self.svd_model = None

    @st.cache_data
    def setup(_self):
        """Simulate ratings and perform SVD"""
        np.random.seed(42)
        n_movies = len(_self.movies_df)
        ratings = []

        for user_id in range(_self.n_users):
            n_rated = np.random.randint(10, 50)
            movie_indices = np.random.choice(n_movies, min(n_rated, n_movies), replace=False)
            for movie_idx in movie_indices:
                base = _self.movies_df.iloc[movie_idx]['imdb_score']
                rating = max(1, min(10, base + np.random.normal(0, 1)))
                ratings.append({'user_id': user_id, 'movie_idx': movie_idx, 'rating': rating})

        ratings_df = pd.DataFrame(ratings)
        user_item = ratings_df.pivot_table(index='user_id', columns='movie_idx', values='rating').fillna(0)
        n_features = user_item.shape[1]
        n_components = min(50, n_features)

        svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = svd.fit_transform(user_item)
        item_factors = svd.components_.T

        _self.user_item_matrix = user_item
        _self.user_factors = user_factors
        _self.item_factors = item_factors
        _self.svd_model = svd
        return user_item

    def recommend(self, user_id=0, n_recommendations=10):
        """Recommend based on collaborative filtering"""
        try:
            user_id = user_id % len(self.user_factors)
            user_vector = self.user_factors[user_id].reshape(1, -1)
            predicted = np.dot(user_vector, self.item_factors.T)[0]

            user_ratings = self.user_item_matrix.iloc[user_id]
            unrated = user_ratings[user_ratings == 0].index

            movie_scores = [(idx, predicted[idx]) for idx in unrated]
            movie_scores = sorted(movie_scores, key=lambda x: x[1], reverse=True)

            top_indices = [i[0] for i in movie_scores[:n_recommendations]]
            recs = self.movies_df.iloc[top_indices].copy()
            recs['predicted_rating'] = [i[1] for i in movie_scores[:n_recommendations]]
            return recs, None
        except Exception as e:
            return None, str(e)


# ---------- Hybrid Recommender ----------
class HybridRecommender(BaseRecommender):
    def __init__(self, content_model, collab_model, content_weight=0.6):
        super().__init__(content_model.movies_df)
        self.content_model = content_model
        self.collab_model = collab_model
        self.content_weight = content_weight

    def recommend(self, movie_title=None, user_id=0, n_recommendations=10):
        """Blend content and collaborative scores"""
        try:
            if not movie_title:
                return self.collab_model.recommend(user_id, n_recommendations)

            content_recs, err1 = self.content_model.recommend(movie_title, n_recommendations * 2)
            collab_recs, err2 = self.collab_model.recommend(user_id, n_recommendations * 2)

            if err1 and err2:
                return None, err1 or err2

            hybrid_scores = {}

            # Merge content-based
            if content_recs is not None:
                for idx, row in content_recs.iterrows():
                    hybrid_scores[idx] = self.content_weight * row['similarity_score']

            # Merge collaborative
            if collab_recs is not None:
                for idx, row in collab_recs.iterrows():
                    hybrid_scores[idx] = hybrid_scores.get(idx, 0) + \
                                         (1 - self.content_weight) * (row['predicted_rating'] / 10)

            sorted_recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
            top_indices = [i[0] for i in sorted_recs[:n_recommendations]]

            recs = self.movies_df.loc[top_indices].copy()
            recs['hybrid_score'] = [hybrid_scores[i] for i in top_indices]
            return recs, None
        except Exception as e:
            return None, str(e)


# ---------- Master Engine ----------
class MovieRecommenderEngine:
    def __init__(self):
        self.movies_df = None
        self.content_recommender = None
        self.collab_recommender = None
        self.hybrid_recommender = None

    def load_data(self, df):
        """Load and preprocess dataset"""
        base = BaseRecommender()
        self.movies_df = base.preprocess_data(df)
        return self.movies_df

    def build_models(self):
        """Initialize all models"""
        self.content_recommender = ContentBasedRecommender(self.movies_df)
        self.content_recommender.build_similarity()

        self.collab_recommender = CollaborativeRecommender(self.movies_df)
        self.collab_recommender.setup()

        self.hybrid_recommender = HybridRecommender(self.content_recommender, self.collab_recommender)

    def recommend(self, method="hybrid", **kwargs):
        """Route to the chosen recommender"""
        if method == "content":
            return self.content_recommender.recommend(**kwargs)
        elif method == "collaborative":
            return self.collab_recommender.recommend(**kwargs)
        else:
            return self.hybrid_recommender.recommend(**kwargs)
