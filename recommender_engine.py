# recommender_engine.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import streamlit as st

class MovieRecommenderEngine:
    """
    Core recommendation engine with content-based, collaborative, and hybrid filtering
    """
    
    def __init__(self):
        self.movies_df = None
        self.content_similarity = None
        self.user_item_matrix = None
        self.svd_model = None
        self.tfidf_vectorizer = None
        self.user_factors = None
        self.item_factors = None
    
    def preprocess_data(self, df):
        """Clean and prepare movie data"""
        # Handle missing values
        df['genres'] = df['genres'].fillna('Unknown')
        df['director_name'] = df['director_name'].fillna('Unknown Director')
        df['actor_1_name'] = df['actor_1_name'].fillna('Unknown Actor')
        df['actor_2_name'] = df['actor_2_name'].fillna('Unknown Actor')
        df['actor_3_name'] = df['actor_3_name'].fillna('Unknown Actor')
        df['imdb_score'] = df['imdb_score'].fillna(df['imdb_score'].mean())
        df['duration'] = df['duration'].fillna(df['duration'].mean())
        
        # Clean movie titles
        df['movie_title'] = df['movie_title'].str.strip()
        df = df.reset_index(drop=True)
        
        # Create combined content features
        df['content_features'] = (
            df['genres'].astype(str) + ' ' +
            df['director_name'].astype(str) + ' ' +
            df['actor_1_name'].astype(str) + ' ' +
            df['actor_2_name'].astype(str) + ' ' +
            df['actor_3_name'].astype(str)
        )
        
        self.movies_df = df
        return df
    
    @st.cache_data
    def build_content_similarity(_self):
        """Build TF-IDF matrix and compute cosine similarity"""
        tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        
        tfidf_matrix = tfidf_vectorizer.fit_transform(_self.movies_df['content_features'])
        content_similarity = cosine_similarity(tfidf_matrix)
        
        _self.content_similarity = content_similarity
        _self.tfidf_vectorizer = tfidf_vectorizer
        
        return content_similarity
    
    @st.cache_data
    def setup_collaborative_filtering(_self, n_users=1000):
        """Create user-item matrix and apply SVD"""
        np.random.seed(42)
        n_movies = len(_self.movies_df)
        
        # Generate simulated ratings
        ratings = []
        for user_id in range(n_users):
            n_rated = np.random.randint(10, 50)
            n_rated = min(n_rated, n_movies)
            movie_indices = np.random.choice(n_movies, n_rated, replace=False)

            
            for movie_idx in movie_indices:
                base_rating = _self.movies_df.iloc[movie_idx]['imdb_score']
                rating = max(1, min(10, base_rating + np.random.normal(0, 1)))
                ratings.append({
                    'user_id': user_id,
                    'movie_idx': movie_idx,
                    'rating': rating
                })
        
        # Create user-item matrix
        ratings_df = pd.DataFrame(ratings)
        user_item_matrix = ratings_df.pivot_table(
            index='user_id', 
            columns='movie_idx', 
            values='rating'
        ).fillna(0)
        
        # Apply SVD
        n_features = user_item_matrix.shape[1]
        n_components = min(50, n_features)


        svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = svd_model.fit_transform(user_item_matrix)
        item_factors = svd_model.components_.T
        
        _self.user_item_matrix = user_item_matrix
        _self.svd_model = svd_model
        _self.user_factors = user_factors
        _self.item_factors = item_factors
        
        return user_item_matrix
    
    def content_based_recommendations(self, movie_title, n_recommendations=10):
        """Generate content-based recommendations"""
        try:
            # Find movie
            movie_matches = self.movies_df[
                self.movies_df['movie_title'].str.contains(movie_title, case=False, na=False)
            ]
            
            if movie_matches.empty:
                return None, f"Movie '{movie_title}' not found."
            
            movie_idx = movie_matches.index[0]
            
            # Get similarity scores
            sim_scores = list(enumerate(self.content_similarity[movie_idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            
            # Get top recommendations
            movie_indices = [i[0] for i in sim_scores[1:n_recommendations+1]]
            recommendations = self.movies_df.iloc[movie_indices].copy()
            recommendations['similarity_score'] = [i[1] for i in sim_scores[1:n_recommendations+1]]
            
            return recommendations, None
            
        except Exception as e:
            return None, f"Error: {str(e)}"
    
    def collaborative_filtering_recommendations(self, user_id=0, n_recommendations=10):
        """Generate collaborative filtering recommendations"""
        try:
            if user_id >= len(self.user_factors):
                user_id = 0
            
            # Calculate predicted ratings
            user_vector = self.user_factors[user_id].reshape(1, -1)
            predicted_ratings = np.dot(user_vector, self.item_factors.T)[0]
            
            # Get unrated movies
            user_ratings = self.user_item_matrix.iloc[user_id]
            unrated_movies = user_ratings[user_ratings == 0].index
            
            # Get top recommendations
            movie_scores = [(idx, predicted_ratings[idx]) for idx in unrated_movies]
            movie_scores = sorted(movie_scores, key=lambda x: x[1], reverse=True)
            
            top_movie_indices = [i[0] for i in movie_scores[:n_recommendations]]
            recommendations = self.movies_df.iloc[top_movie_indices].copy()
            recommendations['predicted_rating'] = [i[1] for i in movie_scores[:n_recommendations]]
            
            return recommendations, None
            
        except Exception as e:
            return None, f"Error: {str(e)}"
    
    def hybrid_recommendations(self, movie_title=None, user_id=0, n_recommendations=10, content_weight=0.6):
        """Generate hybrid recommendations"""
        try:
            if movie_title:
                # Get both types of recommendations
                content_recs, error1 = self.content_based_recommendations(movie_title, n_recommendations*2)
                if error1:
                    return None, error1
                
                collab_recs, error2 = self.collaborative_filtering_recommendations(user_id, n_recommendations*2)
                if error2:
                    return content_recs.head(n_recommendations), None
                
                # Combine scores
                hybrid_scores = {}
                
                # Add content-based scores
                for idx, row in content_recs.iterrows():
                    hybrid_scores[idx] = content_weight * row['similarity_score']
                
                # Add collaborative filtering scores
                for idx, row in collab_recs.iterrows():
                    if idx in hybrid_scores:
                        hybrid_scores[idx] += (1 - content_weight) * (row['predicted_rating'] / 10)
                    else:
                        hybrid_scores[idx] = (1 - content_weight) * (row['predicted_rating'] / 10)
                
                # Sort and get top recommendations
                sorted_recommendations = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
                top_indices = [i[0] for i in sorted_recommendations[:n_recommendations]]
                
                recommendations = self.movies_df.loc[top_indices].copy()
                recommendations['hybrid_score'] = [hybrid_scores[i] for i in top_indices]
                
                return recommendations, None
            else:
                return self.collaborative_filtering_recommendations(user_id, n_recommendations)
                
        except Exception as e:
            return None, f"Error: {str(e)}"