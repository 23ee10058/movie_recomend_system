# app.py - Main Streamlit Application
import streamlit as st
import pandas as pd
import numpy as np

# Import our custom modules
from recommender_engine import MovieRecommenderEngine
from data_utils import load_data_from_file, create_sample_data, get_dataset_stats, get_unique_genres, search_movies
from visualization_utils import (
    create_genre_distribution_chart, 
    create_rating_distribution_chart,
    create_duration_vs_rating_chart,
    create_top_directors_chart,
    display_movie_card
)

# Page configuration
st.set_page_config(
    page_title="🎬 Movie Recommender System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def load_css():
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def initialize_recommender():
    """Initialize the recommendation engine"""
    return MovieRecommenderEngine()

def main():
    # Load custom CSS
    load_css()
    
    # Header
    st.markdown('<h1 class="main-header">🎬 Movie Recommender System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Discover your next favorite movie using AI-powered recommendations</p>', unsafe_allow_html=True)
    
    # Initialize recommender
    recommender = initialize_recommender()
    
    # Sidebar for data upload and settings
    st.sidebar.header("📁 Data & Settings")
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload Movie Dataset (CSV)",
        type=['csv'],
        help="Upload the IMDb movie dataset CSV file"
    )
    
    # Sample data button
    if st.sidebar.button("📊 Use Sample Data"):
        st.sidebar.info("Sample data mode activated!")
        sample_data = create_sample_data()
        recommender.preprocess_data(sample_data)
        recommender.build_content_similarity()
        recommender.setup_collaborative_filtering()
        st.session_state.data_loaded = True
        st.rerun()
    
    # Handle data loading
    if uploaded_file is not None:
        with st.spinner("Loading and preprocessing data..."):
            df, error = load_data_from_file(uploaded_file)
            if error:
                st.error(error)
                return
            
            processed_df = recommender.preprocess_data(df)
            recommender.build_content_similarity()
            recommender.setup_collaborative_filtering()
            st.session_state.data_loaded = True
            st.success(f"✅ Dataset loaded successfully! {len(df)} movies available.")
    
    elif 'data_loaded' not in st.session_state:
        show_welcome_page()
        return
    
    # Main application interface
    if hasattr(recommender, 'movies_df') and recommender.movies_df is not None:
        show_main_app(recommender)

def show_welcome_page():
    """Display welcome page with instructions"""
    st.info("👆 Please upload a movie dataset CSV file to get started, or use the sample data.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Instructions")
        st.markdown("""
        1. **Upload Dataset**: Use the file uploader in the sidebar
        2. **Choose Recommendation Type**: Content-Based, Collaborative, or Hybrid
        3. **Get Recommendations**: Enter a movie title or user preferences
        4. **Explore Results**: View recommendations with detailed information
        """)
    
    with col2:
        st.markdown("### 📊 Dataset Format")
        st.markdown("""
        Your CSV should include columns like:
        - `movie_title` - Name of the movie
        - `genres` - Movie genres (separated by |)
        - `director_name` - Director name
        - `actor_1_name`, `actor_2_name`, `actor_3_name` - Main actors
        - `imdb_score` - IMDb rating
        - `duration` - Movie duration in minutes
        """)
    
    st.markdown("### 🔗 Sample Dataset")
    st.markdown("You can download the IMDb 5000 Movie Dataset from: [Kaggle Link](https://www.kaggle.com/datasets/hetbabariya/imdb-movies-data-collection-5000-records)")

def show_main_app(recommender):
    """Display main application interface"""
    # Dataset overview
    show_dataset_overview(recommender)
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Get Recommendations", 
        "🔍 Search Movies", 
        "📈 Data Analysis", 
        "🎮 Interactive Demo"
    ])
    
    with tab1:
        show_recommendations_tab(recommender)
    
    with tab2:
        show_search_tab(recommender)
    
    with tab3:
        show_analysis_tab(recommender)
    
    with tab4:
        show_demo_tab(recommender)

def show_dataset_overview(recommender):
    """Display dataset statistics"""
    st.markdown("### 📊 Dataset Overview")
    
    stats = get_dataset_stats(recommender.movies_df)
    unique_genres = get_unique_genres(recommender.movies_df)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Movies", stats['total_movies'])
    with col2:
        st.metric("Avg IMDb Score", f"{stats['avg_rating']:.1f}")
    with col3:
        st.metric("Unique Directors", stats['unique_directors'])
    with col4:
        st.metric("Unique Genres", len(unique_genres))

def show_recommendations_tab(recommender):
    """Show recommendations interface"""
    st.header("🎯 Movie Recommendations")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        rec_type = st.selectbox(
            "Choose Recommendation Method",
            ["Content-Based", "Collaborative Filtering", "Hybrid Approach"]
        )
        
        if rec_type in ["Content-Based", "Hybrid Approach"]:
            movie_input = st.selectbox(
                "Select a movie you liked:",
                [""] + sorted(recommender.movies_df['movie_title'].unique().tolist())
            )
        
        if rec_type in ["Collaborative Filtering", "Hybrid Approach"]:
            user_id = st.slider("User ID", 0, 99, 0)
    
    with col2:
        n_recs = st.slider("Number of Recommendations", 1, 20, 10)
        
        if rec_type == "Hybrid Approach":
            content_weight = st.slider("Content Weight", 0.0, 1.0, 0.6, 0.1)
    
    # Generate recommendations
    if st.button("🎬 Get Recommendations", type="primary"):
        generate_recommendations(recommender, rec_type, locals())


    """Generate and display recommendations"""
def generate_recommendations(recommender, rec_type, params):
    """Generate and display recommendations"""
    with st.spinner("Generating recommendations..."):

        recommendations = None
        error = None
        
        if rec_type == "Content-Based":
            movie_input = params.get('movie_input')
            if not movie_input:
                st.warning("⚠️ Please select a movie for content-based recommendations.")
                return
            recommendations, error = recommender.content_based_recommendations(
                movie_input, n_recommendations=params['n_recs']
            )

        elif rec_type == "Collaborative Filtering":
            user_id = params.get('user_id')
            recommendations, error = recommender.collaborative_filtering_recommendations(
                user_id, n_recommendations=params['n_recs']
            )

        elif rec_type == "Hybrid Approach":
            movie_input = params.get('movie_input')
            user_id = params.get('user_id')
            if not movie_input:
                st.warning("⚠️ Please select a movie for hybrid recommendations.")
                return
            recommendations, error = recommender.hybrid_recommendations(
                movie_input,
                user_id,
                n_recommendations=params['n_recs'],
                content_weight=params['content_weight']
            )

        if error:
            st.error(f"❌ {error}")
            return

        if recommendations is None or len(recommendations) == 0:
            st.error("❌ No recommendations found. Try different inputs.")
            return

        st.success("✅ Recommendations generated!")
        for _, row in recommendations.iterrows():
            display_movie_card(row)


# (Your existing code here...)

if __name__ == "__main__":
    main()
