# recommender_engine.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import streamlit as st


# ---------- Cached, standalone computation functions ----------
# These are module-level (not instance methods), so Streamlit's cache key is
# based on the actual data passed in rather than on `self`/`_self`, which
# previously caused every dataset to reuse the first cached result.

@st.cache_data(show_spinner=False)
def _compute_content_similarity(content_features_tuple):
    """Compute TF-IDF cosine similarity matrix for a tuple of content strings."""
    tfidf = TfidfVectorizer(
        max_features=10000,
        stop_words='english',
        lowercase=True,
        ngram_range=(1, 2)
    )
    matrix = tfidf.fit_transform(content_features_tuple)
    similarity = cosine_similarity(matrix)
    return similarity


@st.cache_data(show_spinner=False)
def _compute_collaborative_factors(imdb_scores_tuple, n_movies, n_users, random_seed=42):
    """Simulate ratings and factorize the user-item matrix via TruncatedSVD."""
    rng = np.random.RandomState(random_seed)
    ratings = []

    for user_id in range(n_users):
        n_rated = rng.randint(10, 50)
        n_to_sample = min(n_rated, n_movies)
        movie_indices = rng.choice(n_movies, n_to_sample, replace=False)
        for movie_idx in movie_indices:
            base = imdb_scores_tuple[movie_idx]
            rating = max(1, min(10, base + rng.normal(0, 1)))
            ratings.append({'user_id': user_id, 'movie_idx': movie_idx, 'rating': rating})

    ratings_df = pd.DataFrame(ratings)
    user_item = ratings_df.pivot_table(
        index='user_id', columns='movie_idx', values='rating'
    ).fillna(0)

    n_features = user_item.shape[1]
    # TruncatedSVD requires n_components < n_features (strictly).
    # The original code used min(50, n_features), which could equal
    # n_features and raise a ValueError on small datasets.
    n_components = max(1, min(50, n_features - 1)) if n_features > 1 else 1

    svd = TruncatedSVD(n_components=n_components, random_state=random_seed)
    user_factors = svd.fit_transform(user_item)
    item_factors = svd.components_.T

    return user_item, user_factors, item_factors


# ---------- Base Class for All Recommenders ----------
class BaseRecommender:
    def __init__(self, movies_df=None):
        self.movies_df = movies_df

    def preprocess_data(self, df):
        """Clean and enrich the raw movie dataframe. Safe to call on any input."""
        df = df.copy()

        if 'movie_title' not in df.columns:
            raise ValueError("Dataset is missing the required 'movie_title' column.")

        df['genres'] = df['genres'].fillna('Unknown') if 'genres' in df.columns else 'Unknown'
        df['director_name'] = (
            df['director_name'].fillna('Unknown Director')
            if 'director_name' in df.columns else 'Unknown Director'
        )

        for actor_col in ['actor_1_name', 'actor_2_name', 'actor_3_name']:
            if actor_col in df.columns:
                df[actor_col] = df[actor_col].fillna('Unknown Actor')
            else:
                df[actor_col] = 'Unknown Actor'

        if 'imdb_score' in df.columns:
            df['imdb_score'] = pd.to_numeric(df['imdb_score'], errors='coerce')
        else:
            df['imdb_score'] = np.nan
        df['imdb_score'] = df['imdb_score'].fillna(df['imdb_score'].mean()).fillna(0.0)

        if 'duration' in df.columns:
            df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
        else:
            df['duration'] = np.nan
        df['duration'] = df['duration'].fillna(df['duration'].mean()).fillna(0.0)

        df['movie_title'] = df['movie_title'].astype(str).str.strip()

        # Combine features for content-based filtering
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
        self.content_similarity = None

    def build_similarity(self):
        """Compute (and cache) the TF-IDF cosine similarity matrix."""
        if self.movies_df is None or len(self.movies_df) == 0:
            raise ValueError("No movie data available to build a similarity matrix.")

        content_tuple = tuple(self.movies_df['content_features'].astype(str).tolist())
        self.content_similarity = _compute_content_similarity(content_tuple)
        return self.content_similarity

    def recommend(self, movie_title, n_recommendations=10):
        """Return movies most similar in content to `movie_title`."""
        try:
            if self.content_similarity is None:
                return None, "Content similarity matrix has not been built yet."

            matches = self.movies_df[
                self.movies_df['movie_title'].str.contains(movie_title, case=False, na=False)
            ]
            if matches.empty:
                return None, f"No movie found for '{movie_title}'"

            idx = matches.index[0]
            sim_scores = list(enumerate(self.content_similarity[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            # Explicitly exclude the queried movie itself rather than assuming
            # it's always first (ties in similarity could break that assumption).
            sim_scores = [s for s in sim_scores if s[0] != idx]

            top = sim_scores[:n_recommendations]
            top_indices = [i[0] for i in top]
            recs = self.movies_df.iloc[top_indices].copy()
            recs['similarity_score'] = [i[1] for i in top]

            return recs, None
        except Exception as e:
            return None, str(e)


# ---------- Collaborative Filtering ----------
class CollaborativeRecommender(BaseRecommender):
    def __init__(self, movies_df=None, n_users=1000, random_seed=42):
        super().__init__(movies_df)
        self.n_users = n_users
        self.random_seed = random_seed
        self.user_item_matrix = None
        self.user_factors = None
        self.item_factors = None

    def setup(self):
        """Simulate ratings and perform (cached) SVD factorization."""
        if self.movies_df is None or len(self.movies_df) == 0:
            raise ValueError("No movie data available to set up collaborative filtering.")

        n_movies = len(self.movies_df)
        imdb_scores_tuple = tuple(self.movies_df['imdb_score'].astype(float).tolist())

        user_item, user_factors, item_factors = _compute_collaborative_factors(
            imdb_scores_tuple, n_movies, self.n_users, self.random_seed
        )

        self.user_item_matrix = user_item
        self.user_factors = user_factors
        self.item_factors = item_factors
        return user_item

    def recommend(self, user_id=0, n_recommendations=10):
        """Recommend unrated movies based on predicted collaborative-filtering scores."""
        try:
            if self.user_factors is None:
                return None, "Collaborative filtering has not been set up yet."

            user_id = int(user_id) % len(self.user_factors)
            user_vector = self.user_factors[user_id].reshape(1, -1)
            predicted = np.dot(user_vector, self.item_factors.T)[0]

            user_ratings = self.user_item_matrix.iloc[user_id]
            unrated = user_ratings[user_ratings == 0].index

            movie_scores = [(idx, predicted[idx]) for idx in unrated]
            movie_scores = sorted(movie_scores, key=lambda x: x[1], reverse=True)

            top = movie_scores[:n_recommendations]
            top_indices = [i[0] for i in top]
            recs = self.movies_df.iloc[top_indices].copy()
            recs['predicted_rating'] = [i[1] for i in top]
            return recs, None
        except Exception as e:
            return None, str(e)


# ---------- Hybrid Recommender ----------
class HybridRecommender(BaseRecommender):
    def __init__(self, content_model=None, collab_model=None, content_weight=0.6):
        # Defaults of None let this be constructed before its dependent
        # models exist yet; recommend() checks for that and reports clearly.
        movies_df = content_model.movies_df if content_model is not None else None
        super().__init__(movies_df)
        self.content_model = content_model
        self.collab_model = collab_model
        self.content_weight = content_weight

    def recommend(self, movie_title=None, user_id=0, n_recommendations=10, content_weight=None):
        """Blend content-based and collaborative scores."""
        try:
            if self.content_model is None or self.collab_model is None:
                return None, "Hybrid recommender is missing its content/collaborative models."

            weight = self.content_weight if content_weight is None else content_weight

            if not movie_title:
                return self.collab_model.recommend(user_id, n_recommendations)

            content_recs, err1 = self.content_model.recommend(movie_title, n_recommendations * 2)
            collab_recs, err2 = self.collab_model.recommend(user_id, n_recommendations * 2)

            if content_recs is None and collab_recs is None:
                return None, err1 or err2 or "No recommendations available."

            hybrid_scores = {}

            if content_recs is not None:
                for idx, row in content_recs.iterrows():
                    hybrid_scores[idx] = weight * row['similarity_score']

            if collab_recs is not None:
                for idx, row in collab_recs.iterrows():
                    hybrid_scores[idx] = hybrid_scores.get(idx, 0) + \
                        (1 - weight) * (row['predicted_rating'] / 10)

            if not hybrid_scores:
                return None, "No overlapping recommendations found."

            sorted_recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
            top_indices = [i[0] for i in sorted_recs[:n_recommendations]]

            recs = self.movies_df.loc[top_indices].copy()
            recs['hybrid_score'] = [hybrid_scores[i] for i in top_indices]
            return recs, None
        except Exception as e:
            return None, str(e)


# ---------- Master Engine (the facade app.py talks to) ----------
class MovieRecommenderEngine:
    def __init__(self):
        self.movies_df = None
        self.content_recommender = None
        self.collab_recommender = None
        self.hybrid_recommender = None

    def preprocess_data(self, df):
        """Clean/prepare the dataset and store it on the engine."""
        base = BaseRecommender()
        self.movies_df = base.preprocess_data(df)
        return self.movies_df

    def load_data(self, df):
        """Alias for preprocess_data, kept for convenience."""
        return self.preprocess_data(df)

    def build_content_similarity(self):
        """Build the content-based model. Called by app.py after loading data."""
        if self.movies_df is None:
            raise ValueError("Call preprocess_data() before building the content similarity matrix.")
        self.content_recommender = ContentBasedRecommender(self.movies_df)
        self.content_recommender.build_similarity()
        return self.content_recommender

    def setup_collaborative_filtering(self):
        """Build the collaborative-filtering model. Called by app.py after loading data."""
        if self.movies_df is None:
            raise ValueError("Call preprocess_data() before setting up collaborative filtering.")
        self.collab_recommender = CollaborativeRecommender(self.movies_df)
        self.collab_recommender.setup()
        return self.collab_recommender

    def _ensure_hybrid(self, content_weight=0.6):
        if self.content_recommender is None or self.collab_recommender is None:
            raise ValueError(
                "Build both the content and collaborative models before using the hybrid recommender."
            )
        self.hybrid_recommender = HybridRecommender(
            self.content_recommender, self.collab_recommender, content_weight=content_weight
        )
        return self.hybrid_recommender

    def build_models(self):
        """Convenience method to build all three models in one call."""
        self.build_content_similarity()
        self.setup_collaborative_filtering()
        self._ensure_hybrid()

    # ---- Methods app.py calls directly ----
    def content_based_recommendations(self, movie_title, n_recommendations=10):
        if self.content_recommender is None:
            return None, "Content-based model has not been built yet."
        return self.content_recommender.recommend(movie_title, n_recommendations)

    def collaborative_filtering_recommendations(self, user_id=0, n_recommendations=10):
        if self.collab_recommender is None:
            return None, "Collaborative filtering model has not been set up yet."
        return self.collab_recommender.recommend(user_id, n_recommendations)

    def hybrid_recommendations(self, movie_title, user_id=0, n_recommendations=10, content_weight=0.6):
        self._ensure_hybrid(content_weight)
        return self.hybrid_recommender.recommend(
            movie_title=movie_title,
            user_id=user_id,
            n_recommendations=n_recommendations,
            content_weight=content_weight
        )

    def recommend(self, method="hybrid", **kwargs):
        """Generic router, kept for backward compatibility."""
        if method == "content":
            return self.content_based_recommendations(**kwargs)
        elif method == "collaborative":
            return self.collaborative_filtering_recommendations(**kwargs)
        else:
            return self.hybrid_recommendations(**kwargs)