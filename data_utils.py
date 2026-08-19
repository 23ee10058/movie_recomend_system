# data_utils.py
import pandas as pd
import streamlit as st

REQUIRED_COLUMNS = ['movie_title', 'genres', 'director_name', 'imdb_score', 'duration']


@st.cache_data
def load_data_from_file(uploaded_file):
    """Load CSV data from uploaded file, validating required columns up front."""
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        return None, f"Error loading data: {e}"

    if len(df) == 0:
        return None, "The uploaded file contains no rows."

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, f"Missing required column(s): {', '.join(missing)}"

    return df, None


def create_sample_data():
    """Create sample movie data for demonstration"""
    sample_movies = {
        'movie_title': [
            'Avatar', 'Titanic', 'The Dark Knight', 'Inception', 'Interstellar',
            'The Godfather', 'Pulp Fiction', 'The Matrix', 'Forrest Gump', 'The Lion King',
            'Jurassic Park', 'Star Wars', 'The Avengers', 'Iron Man', 'Spider-Man',
            'Harry Potter', 'Lord of the Rings', 'Pirates of the Caribbean', 'Transformers', 'Fast Five'
        ],
        'genres': [
            'Action|Adventure|Fantasy', 'Drama|Romance', 'Action|Crime|Drama',
            'Action|Sci-Fi|Thriller', 'Adventure|Drama|Sci-Fi',
            'Crime|Drama', 'Crime|Drama', 'Action|Sci-Fi', 'Drama|Romance',
            'Animation|Adventure|Family',
            'Adventure|Sci-Fi|Thriller', 'Adventure|Fantasy|Sci-Fi', 'Action|Adventure|Sci-Fi',
            'Action|Adventure|Sci-Fi', 'Action|Adventure|Sci-Fi',
            'Adventure|Family|Fantasy', 'Adventure|Drama|Fantasy', 'Action|Adventure|Fantasy',
            'Action|Adventure|Sci-Fi', 'Action|Crime|Thriller'
        ],
        'director_name': [
            'James Cameron', 'James Cameron', 'Christopher Nolan', 'Christopher Nolan',
            'Christopher Nolan',
            'Francis Ford Coppola', 'Quentin Tarantino', 'The Wachowskis', 'Robert Zemeckis',
            'Roger Allers',
            'Steven Spielberg', 'George Lucas', 'Joss Whedon', 'Jon Favreau', 'Sam Raimi',
            'Chris Columbus', 'Peter Jackson', 'Gore Verbinski', 'Michael Bay', 'Justin Lin'
        ],
        'actor_1_name': [
            'Sam Worthington', 'Leonardo DiCaprio', 'Christian Bale', 'Leonardo DiCaprio',
            'Matthew McConaughey',
            'Marlon Brando', 'John Travolta', 'Keanu Reeves', 'Tom Hanks', 'Matthew Broderick',
            'Sam Neill', 'Mark Hamill', 'Robert Downey Jr.', 'Robert Downey Jr.', 'Tobey Maguire',
            'Daniel Radcliffe', 'Elijah Wood', 'Johnny Depp', 'Shia LaBeouf', 'Vin Diesel'
        ],
        'actor_2_name': [
            'Zoe Saldana', 'Kate Winslet', 'Heath Ledger', 'Marion Cotillard', 'Anne Hathaway',
            'Al Pacino', 'Samuel L. Jackson', 'Laurence Fishburne', 'Robin Wright', 'Jeremy Irons',
            'Laura Dern', 'Harrison Ford', 'Chris Evans', 'Gwyneth Paltrow', 'Kirsten Dunst',
            'Rupert Grint', 'Ian McKellen', 'Orlando Bloom', 'Megan Fox', 'Paul Walker'
        ],
        'actor_3_name': [
            'Sigourney Weaver', 'Billy Zane', 'Aaron Eckhart', 'Tom Hardy', 'Jessica Chastain',
            'James Caan', 'Uma Thurman', 'Carrie-Anne Moss', 'Gary Sinise', 'James Earl Jones',
            'Jeff Goldblum', 'Carrie Fisher', 'Scarlett Johansson', 'Terrence Howard',
            'James Franco',
            'Emma Watson', 'Viggo Mortensen', 'Keira Knightley', 'Josh Duhamel',
            'Michelle Rodriguez'
        ],
        'imdb_score': [
            7.8, 7.8, 9.0, 8.8, 8.6, 9.2, 8.9, 8.7, 8.8, 8.5,
            8.1, 8.6, 8.0, 7.9, 7.3, 7.6, 8.9, 7.0, 6.0, 7.3
        ],
        'duration': [
            162, 194, 152, 148, 169, 175, 154, 136, 142, 88,
            127, 121, 143, 126, 121, 152, 178, 143, 144, 130
        ]
    }

    return pd.DataFrame(sample_movies)


def get_dataset_stats(df):
    """Calculate and return dataset statistics"""
    stats = {
        'total_movies': len(df),
        'avg_rating': df['imdb_score'].mean(),
        'rating_std': df['imdb_score'].std(),
        'avg_duration': df['duration'].mean(),
        'unique_directors': df['director_name'].nunique(),
        'missing_values': df.isnull().sum().sum()
    }
    return stats


def get_unique_genres(df):
    """Extract all unique genres from the dataset"""
    all_genres = set()
    for genres in df['genres'].dropna():
        if isinstance(genres, str):
            genre_list = [g.strip() for g in genres.split('|')]
            all_genres.update(genre_list)
    return sorted(all_genres)


def search_movies(df, query, search_type='title'):
    """Search movies by different criteria"""
    if search_type.lower() == 'title':
        results = df[df['movie_title'].str.contains(query, case=False, na=False)]
    elif search_type.lower() == 'genre':
        results = df[df['genres'].str.contains(query, case=False, na=False)]
    elif search_type.lower() == 'director':
        results = df[df['director_name'].str.contains(query, case=False, na=False)]
    elif search_type.lower() == 'actor':
        results = df[
            df['actor_1_name'].str.contains(query, case=False, na=False) |
            df['actor_2_name'].str.contains(query, case=False, na=False) |
            df['actor_3_name'].str.contains(query, case=False, na=False)
        ]
    else:
        return pd.DataFrame()  # Empty dataframe for invalid search type

    return results