# visualization_utils.py
import pandas as pd
import plotly.express as px
import streamlit as st


def create_genre_distribution_chart(df):
    """Create bar chart for genre distribution"""
    all_genres = []
    for genres in df['genres'].dropna():
        if isinstance(genres, str):
            genre_list = [g.strip() for g in genres.split('|')]
            all_genres.extend(genre_list)

    genre_counts = pd.Series(all_genres).value_counts().head(15)

    fig = px.bar(
        x=genre_counts.values,
        y=genre_counts.index,
        orientation='h',
        title="Top 15 Movie Genres",
        labels={'x': 'Number of Movies', 'y': 'Genre'},
        color=genre_counts.values,
        color_continuous_scale='Blues'
    )

    fig.update_layout(
        height=500,
        showlegend=False,
        yaxis={'categoryorder': 'total ascending'}
    )

    return fig


def create_rating_distribution_chart(df):
    """Create histogram for IMDb score distribution"""
    fig = px.histogram(
        df,
        x='imdb_score',
        nbins=30,
        title="Distribution of IMDb Scores",
        labels={'imdb_score': 'IMDb Score', 'count': 'Number of Movies'},
        color_discrete_sequence=['#1f77b4']
    )

    mean_score = df['imdb_score'].mean()
    fig.add_vline(
        x=mean_score,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {mean_score:.2f}"
    )

    fig.update_layout(height=400)
    return fig


def create_duration_vs_rating_chart(df):
    """Create scatter plot for duration vs rating"""
    plot_df = df.sample(1000, random_state=42) if len(df) > 1000 else df

    fig = px.scatter(
        plot_df,
        x='duration',
        y='imdb_score',
        title="Movie Duration vs IMDb Score",
        labels={'duration': 'Duration (minutes)', 'imdb_score': 'IMDb Score'},
        opacity=0.6,
        color='imdb_score',
        color_continuous_scale='Viridis'
    )

    fig.update_layout(height=400)
    return fig


def create_top_directors_chart(df):
    """Create bar chart for top directors"""
    director_counts = df['director_name'].value_counts().head(10)

    fig = px.bar(
        x=director_counts.index,
        y=director_counts.values,
        title="Top 10 Directors by Number of Movies",
        labels={'x': 'Director', 'y': 'Number of Movies'},
        color=director_counts.values,
        color_continuous_scale='Reds'
    )

    fig.update_xaxes(tickangle=45)
    fig.update_layout(height=400, showlegend=False)
    return fig


def _fmt(value, number_format=None, default="N/A"):
    """Safely format a value that might be missing or NaN for display in HTML."""
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if number_format:
        try:
            return format(value, number_format)
        except (ValueError, TypeError):
            return str(value)
    return str(value)


def display_movie_card(movie, index=None, score_type=None, score_value=None):
    """Display a movie as a styled card"""
    title = movie.get('movie_title', 'Unknown Title')
    header = f"#{index}: {title}" if index else title

    card_html = f"""
    <div style="
        background: white;
        color: #222;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    ">
        <h4 style="color:#1f2937;">{header}</h4>
        <p><strong>Genre:</strong> {movie.get('genres', 'N/A')}</p>
        <p><strong>Director:</strong> {movie.get('director_name', 'N/A')}</p>
        <p><strong>IMDb Score:</strong> {_fmt(movie.get('imdb_score'), '.1f')}/10</p>
        <p><strong>Duration:</strong> {_fmt(movie.get('duration'), '.0f')} minutes</p>
        <p><strong>Main Actors:</strong> {movie.get('actor_1_name', 'N/A')}, {movie.get('actor_2_name', 'N/A')}</p>
    """

    if score_type and score_value is not None:
        card_html += f'<p><strong>{score_type}:</strong> {score_value}</p>'

    card_html += "</div>"

    st.markdown(card_html, unsafe_allow_html=True)


def create_recommendation_comparison_chart(content_recs, collab_recs, hybrid_recs):
    """Create a comparison chart for different recommendation methods"""
    data = {
        'Method': ['Content-Based', 'Collaborative', 'Hybrid'],
        'Avg_Score': [
            content_recs['similarity_score'].mean() if content_recs is not None and 'similarity_score' in content_recs else 0,
            collab_recs['predicted_rating'].mean() if collab_recs is not None and 'predicted_rating' in collab_recs else 0,
            hybrid_recs['hybrid_score'].mean() if hybrid_recs is not None and 'hybrid_score' in hybrid_recs else 0
        ]
    }

    fig = px.bar(
        data,
        x='Method',
        y='Avg_Score',
        title="Average Recommendation Scores by Method",
        color='Method'
    )

    return fig