# app.py - Main Streamlit Application
import streamlit as st
import pandas as pd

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
def initialize_recommender_engine():
    """Initialize the recommendation engine (cached as a resource across reruns)"""
    return MovieRecommenderEngine()


def main():
    load_css()

    st.markdown('<h1 class="main-header">🎬 Movie Recommender System</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Discover your next favorite movie using AI-powered recommendations</p>',
        unsafe_allow_html=True
    )

    recommender = initialize_recommender_engine()

    # Sidebar for data upload and settings
    st.sidebar.header("📁 Data & Settings")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Movie Dataset (CSV)",
        type=['csv'],
        help="Upload the IMDb movie dataset CSV file"
    )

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

            try:
                recommender.preprocess_data(df)
                recommender.build_content_similarity()
                recommender.setup_collaborative_filtering()
                st.session_state.data_loaded = True
                st.success(f"✅ Dataset loaded successfully! {len(df)} movies available.")
            except Exception as e:
                st.error(f"❌ Failed to process dataset: {e}")
                return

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
    st.markdown(
        "You can download the IMDb 5000 Movie Dataset from: "
        "[Kaggle Link](https://www.kaggle.com/datasets/hetbabariya/imdb-movies-data-collection-5000-records)"
    )


def show_main_app(recommender):
    """Display main application interface"""
    show_dataset_overview(recommender)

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

    movie_input = ""
    user_id = 0
    content_weight = 0.6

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

    if st.button("🎬 Get Recommendations", type="primary"):
        params = {
            'movie_input': movie_input,
            'user_id': user_id,
            'n_recs': n_recs,
            'content_weight': content_weight,
        }
        generate_recommendations(recommender, rec_type, params)


def generate_recommendations(recommender, rec_type, params):
    """Generate and display recommendations"""
    with st.spinner("Generating recommendations..."):
        recommendations = None
        error = None
        score_type = None
        score_col = None

        if rec_type == "Content-Based":
            movie_input = params.get('movie_input')
            if not movie_input:
                st.warning("⚠️ Please select a movie for content-based recommendations.")
                return
            recommendations, error = recommender.content_based_recommendations(
                movie_input, n_recommendations=params['n_recs']
            )
            score_type, score_col = "Similarity", "similarity_score"

        elif rec_type == "Collaborative Filtering":
            user_id = params.get('user_id', 0)
            recommendations, error = recommender.collaborative_filtering_recommendations(
                user_id, n_recommendations=params['n_recs']
            )
            score_type, score_col = "Predicted Rating", "predicted_rating"

        elif rec_type == "Hybrid Approach":
            movie_input = params.get('movie_input')
            user_id = params.get('user_id', 0)
            if not movie_input:
                st.warning("⚠️ Please select a movie for hybrid recommendations.")
                return
            recommendations, error = recommender.hybrid_recommendations(
                movie_input,
                user_id,
                n_recommendations=params['n_recs'],
                content_weight=params.get('content_weight', 0.6)
            )
            score_type, score_col = "Hybrid Score", "hybrid_score"

        if error:
            st.error(f"❌ {error}")
            return

        if recommendations is None or len(recommendations) == 0:
            st.error("❌ No recommendations found. Try different inputs.")
            return

        st.success("✅ Recommendations generated!")
        for i, (_, row) in enumerate(recommendations.iterrows(), start=1):
            score_value = None
            if score_col is not None and score_col in row and pd.notna(row[score_col]):
                score_value = f"{row[score_col]:.3f}"
            display_movie_card(row, index=i, score_type=score_type, score_value=score_value)


def show_search_tab(recommender):
    """Search movies by title, genre, director, or actor"""
    st.header("🔍 Search Movies")

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Search query", placeholder="e.g. 'Inception', 'Nolan', 'Sci-Fi'")
    with col2:
        search_type = st.selectbox("Search by", ["Title", "Genre", "Director", "Actor"])

    if query:
        results = search_movies(recommender.movies_df, query, search_type=search_type)

        if results is None or len(results) == 0:
            st.warning(f"No movies found matching '{query}' in {search_type.lower()}.")
        else:
            st.success(f"Found {len(results)} movie(s).")
            max_display = 50
            for _, row in results.head(max_display).iterrows():
                display_movie_card(row)
            if len(results) > max_display:
                st.caption(f"Showing first {max_display} of {len(results)} results.")
    else:
        st.info("Enter a search term above to find movies.")


def show_analysis_tab(recommender):
    """Show dataset visualizations"""
    st.header("📈 Data Analysis")

    df = recommender.movies_df

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(create_rating_distribution_chart(df), use_container_width=True)
    with col2:
        st.plotly_chart(create_top_directors_chart(df), use_container_width=True)

    st.plotly_chart(create_genre_distribution_chart(df), use_container_width=True)
    st.plotly_chart(create_duration_vs_rating_chart(df), use_container_width=True)


def show_demo_tab(recommender):
    """A lightweight interactive demo: surprise-me picker + quick genre filter"""
    st.header("🎮 Interactive Demo")

    df = recommender.movies_df

    st.subheader("🎲 Surprise Me")
    st.write("Not sure what to watch? Get a random pick from the dataset.")
    if st.button("🎲 Pick a random movie"):
        random_movie = df.sample(1).iloc[0]
        display_movie_card(random_movie)

    st.divider()

    st.subheader("🎭 Browse by Genre")
    unique_genres = get_unique_genres(df)
    if unique_genres:
        selected_genre = st.selectbox("Pick a genre to explore", unique_genres)
        if selected_genre:
            genre_matches = df[df['genres'].str.contains(selected_genre, case=False, na=False)]
            top_matches = genre_matches.sort_values('imdb_score', ascending=False).head(5)
            if len(top_matches) == 0:
                st.info(f"No movies found for genre '{selected_genre}'.")
            else:
                st.caption(f"Top {len(top_matches)} '{selected_genre}' movies by IMDb score:")
                for _, row in top_matches.iterrows():
                    display_movie_card(row)
    else:
        st.info("No genre information available in this dataset.")


if __name__ == "__main__":
    main()