import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from recommender import MovieDataProcessor, HybridRecommender
import os
from datetime import datetime

# Page config
st.set_page_config(
    page_title="🎬 Hybrid Movie Recommender",
    page_icon="🍿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .recommendation-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 0.75rem;
        color: white;
        margin: 0.5rem 0;
    }
    h1, h2, h3 {
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_data_and_model():
    """Load data and train model"""
    
    # Load data
    processor = MovieDataProcessor('data/movies.csv', 'data/ratings.csv')
    movies_df, ratings_df = processor.load_data()
    movies_df, genre_list = processor.preprocess_genres()
    merged_df = processor.merge_data()
    user_item_matrix = processor.get_user_item_matrix()
    stats = processor.get_statistics()
    
    # Train model
    recommender = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
    recommender.fit(movies_df, ratings_df, user_item_matrix, genre_list)
    
    return {
        'processor': processor,
        'movies_df': movies_df,
        'ratings_df': ratings_df,
        'merged_df': merged_df,
        'user_item_matrix': user_item_matrix,
        'genre_list': genre_list,
        'recommender': recommender,
        'stats': stats
    }

def main():
    # Header
    st.markdown("# 🎬 Hybrid Movie Recommendation System")
    st.markdown("*Powered by Collaborative Filtering + Content-Based Filtering*")
    st.divider()
    
    # Load data
    with st.spinner("Loading data and training model..."):
        data = load_data_and_model()
    
    movies_df = data['movies_df']
    ratings_df = data['ratings_df']
    recommender = data['recommender']
    stats = data['stats']
    genre_list = data['genre_list']
    user_item_matrix = data['user_item_matrix']
    
    # Sidebar
    st.sidebar.markdown("## 📊 Controls")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Recommendations",
        "📈 Analytics",
        "👤 User Profile",
        "🎬 Movie Info",
        "ℹ️ About"
    ])
    
    with tab1:
        st.markdown("## Get Personalized Recommendations")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            user_id = st.slider(
                "Select User ID:",
                min_value=1,
                max_value=stats['n_users'],
                value=1,
                step=1
            )
        
        with col2:
            n_recommendations = st.slider(
                "Number of Recommendations:",
                min_value=3,
                max_value=20,
                value=10,
                step=1
            )
        
        st.divider()
        
        # Get recommendations
        recommendations = recommender.recommend(
            user_id - 1,  # Convert to 0-indexed
            n_recommendations=n_recommendations
        )
        
        if recommendations:
            st.success(f"✅ Found {len(recommendations)} recommendations for User #{user_id}")
            
            # Display as cards with metrics
            for idx, rec in enumerate(recommendations, 1):
                with st.container():
                    col1, col2, col3, col4, col5 = st.columns([0.5, 3, 1.5, 1.5, 1.5])
                    
                    with col1:
                        st.metric("Rank", f"#{idx}")
                    
                    with col2:
                        st.markdown(f"**{rec['title']}**")
                        st.caption(f"Genres: {rec['genres']}")
                    
                    with col3:
                        st.metric("CF Score", f"{rec['cf_score']:.3f}")
                    
                    with col4:
                        st.metric("CB Score", f"{rec['cb_score']:.3f}")
                    
                    with col5:
                        confidence = rec['confidence']
                        st.metric("Overall Score", f"{confidence:.3f}")
                    
                    st.divider()
        else:
            st.warning("⚠️ No recommendations found. Try a different user.")
        
        # Advanced options
        st.sidebar.markdown("### 🔧 Advanced Settings")
        cf_weight = st.sidebar.slider("CF Weight", 0.0, 1.0, 0.6, 0.1)
        cb_weight = st.sidebar.slider("CB Weight", 0.0, 1.0, 0.4, 0.1)
        
        if cf_weight + cb_weight != 1.0:
            st.sidebar.warning("Weights should sum to 1.0")
    
    with tab2:
        st.markdown("## 📊 Dataset Analytics")
        
        # Key statistics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("👥 Total Users", f"{stats['n_users']:,}")
        
        with col2:
            st.metric("🎬 Total Movies", f"{stats['n_movies']:,}")
        
        with col3:
            st.metric("⭐ Total Ratings", f"{stats['n_ratings']:,}")
        
        with col4:
            st.metric("🎯 Avg Rating", f"{stats['rating_mean']:.2f}")
        
        with col5:
            st.metric("📊 Sparsity", f"{stats['sparsity']*100:.2f}%")
        
        st.divider()
        
        # Rating distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Rating Distribution")
            rating_counts = ratings_df['rating'].value_counts().sort_index()
            fig = px.bar(
                x=rating_counts.index,
                y=rating_counts.values,
                labels={'x': 'Rating', 'y': 'Count'},
                title="User Rating Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Ratings per User")
            user_rating_counts = ratings_df.groupby('userId').size()
            fig = px.histogram(
                user_rating_counts,
                nbins=50,
                title="Distribution of Ratings per User"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Top rated movies
        st.markdown("### 🏆 Top 15 Highest Rated Movies")
        top_movies = ratings_df.groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
        top_movies = top_movies[top_movies['count'] >= 5]  # At least 5 ratings
        top_movies = top_movies.sort_values('mean', ascending=False).head(15)
        
        # Merge with movie names
        top_movies = top_movies.merge(movies_df[['movieId', 'title']], on='movieId')
        
        fig = px.bar(
            top_movies,
            x='mean',
            y='title',
            orientation='h',
            title="Top Rated Movies (min 5 ratings)",
            labels={'mean': 'Avg Rating', 'title': 'Movie'},
            color='count'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Genre analysis
        st.markdown("### 🎭 Genre Popularity")
        genre_counts = {}
        for genres_str in movies_df['genres']:
            for genre in genres_str.split('|'):
                if genre != '(no genres listed)':
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        genre_df = pd.DataFrame(
            list(genre_counts.items()),
            columns=['Genre', 'Count']
        ).sort_values('Count', ascending=True)
        
        fig = px.barh(
            genre_df,
            x='Count',
            y='Genre',
            title="Movies per Genre"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("## 👤 User Profile Analysis")
        
        user_id_profile = st.number_input(
            "Enter User ID:",
            min_value=1,
            max_value=stats['n_users'],
            value=1
        )
        
        user_stats = recommender.get_user_stats(user_id_profile - 1)
        
        if user_stats:
            # User statistics
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("📊 Movies Rated", user_stats['n_movies_rated'])
            
            with col2:
                st.metric("⭐ Avg Rating", f"{user_stats['avg_rating']:.2f}")
            
            with col3:
                st.metric("🔼 Max Rating", f"{user_stats['max_rating']:.1f}")
            
            with col4:
                st.metric("🔽 Min Rating", f"{user_stats['min_rating']:.1f}")
            
            with col5:
                top_rated_idx = user_stats['top_rated']
                if top_rated_idx < len(movies_df):
                    top_movie = movies_df.iloc[top_rated_idx]['title']
                    st.metric("⭐ Top Movie", top_movie[:20] + "...")
            
            st.divider()
            
            # User's rated movies
            st.markdown("### Movies Rated by This User")
            user_ratings = ratings_df[ratings_df['userId'] == user_id_profile].copy()
            user_ratings = user_ratings.merge(movies_df[['movieId', 'title', 'genres']], on='movieId')
            user_ratings = user_ratings.sort_values('rating', ascending=False)
            
            st.dataframe(
                user_ratings[['title', 'genres', 'rating']].head(20),
                use_container_width=True
            )
        else:
            st.warning("⚠️ User not found in database")
    
    with tab4:
        st.markdown("## 🎬 Movie Information")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            selected_movie = st.selectbox(
                "Search Movie:",
                options=movies_df['title'].values
            )
        
        with col2:
            if st.button("🔍 Search"):
                pass
        
        # Display movie info
        movie_info = movies_df[movies_df['title'] == selected_movie].iloc[0]
        movie_id = int(movie_info['movieId'])
        
        st.divider()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"### {movie_info['title']}")
            st.markdown(f"**Genres:** {movie_info['genres']}")
        
        with col2:
            # Get ratings for this movie
            movie_ratings = ratings_df[ratings_df['movieId'] == movie_id]['rating']
            if len(movie_ratings) > 0:
                st.metric("⭐ Avg Rating", f"{movie_ratings.mean():.2f}")
                st.metric("👥 # Ratings", len(movie_ratings))
        
        st.divider()
        
        # Rating distribution for this movie
        if len(movie_ratings) > 0:
            st.markdown("### Rating Distribution")
            fig = px.histogram(
                movie_ratings,
                nbins=10,
                title=f"Rating Distribution for {movie_info['title']}"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab5:
        st.markdown("## ℹ️ About This System")
        
        st.markdown("""
        ### 🎯 What is a Hybrid Recommendation System?
        
        This system combines two powerful recommendation approaches:
        
        **1. Collaborative Filtering (CF) - 60% weight**
        - Finds patterns in user behavior
        - Recommends movies that similar users liked
        - Uses Singular Value Decomposition (SVD)
        - Great for discovering unexpected items
        
        **2. Content-Based Filtering (CB) - 40% weight**
        - Analyzes movie genres and characteristics
        - Recommends movies similar to ones you liked
        - Uses cosine similarity between genre vectors
        - More interpretable and explainable
        
        ### 📊 Dataset Statistics
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info(f"**Users:** {stats['n_users']:,}")
        with col2:
            st.info(f"**Movies:** {stats['n_movies']:,}")
        with col3:
            st.info(f"**Ratings:** {stats['n_ratings']:,}")
        
        st.markdown(f"""
        - **Rating Range:** {stats['rating_min']} - {stats['rating_max']} stars
        - **Average Rating:** {stats['rating_mean']:.2f} stars
        - **Matrix Sparsity:** {stats['sparsity']*100:.2f}%
        - **Genres:** {len(genre_list)} unique genres
        
        ### 🚀 How It Works
        
        1. **Data Processing**
           - Loads movie and rating data
           - One-hot encodes genres
           - Creates user-item interaction matrix
        
        2. **Model Training**
           - **CF Model:** SVD decomposition (15 latent factors, 50 epochs)
           - **CB Model:** Genre similarity computation
        
        3. **Recommendation Generation**
           - Predicts user ratings using CF
           - Scores movies by genre similarity using CB
           - Combines both scores (hybrid approach)
           - Excludes already-rated movies
           - Returns top-N recommendations with confidence scores
        
        ### 📈 Evaluation Metrics
        
        - **RMSE:** Rating prediction accuracy
        - **Precision@K:** How many top-K recommendations were relevant
        - **Recall@K:** Coverage of relevant items in top-K
        - **NDCG:** Ranking quality considering position
        
        ### 💾 Model Architecture
        
        ```
        User-Item Matrix (sparse)
              ↓
        ├─→ Collaborative Filtering (SVD)
        │   ├─ User Factors (N_users × 15)
        │   ├─ Item Factors (N_items × 15)
        │   └─ Biases
        │
        └─→ Content-Based (Genre Similarity)
            ├─ Genre Vectors
            └─ Cosine Similarity
              ↓
        Hybrid Score = 0.6×CF + 0.4×CB
              ↓
        Top-N Recommendations
        ```
        
        ### 🔧 Technologies Used
        
        - **Python 3.11** - Core language
        - **Streamlit** - Interactive UI
        - **Scikit-learn** - ML algorithms
        - **Pandas & NumPy** - Data processing
        - **Plotly** - Interactive visualizations
        
        ### 📧 Contact & Feedback
        
        Built with ❤️ using Hybrid Recommendation Techniques
        
        **Key Insights:**
        - Sparse data (98.3% sparsity) requires smart modeling
        - Hybrid approach leverages strengths of both CF and CB
        - Cold-start problem handled through CB fallback
        - Scalable to millions of users and items
        """)
        
        # Project info
        st.divider()
        st.markdown("### 📋 Project Structure")
        st.code("""
movie-recommender/
├── data/
│   ├── movies.csv
│   └── ratings.csv
├── models/
│   └── hybrid_recommender.pkl (generated)
├── recommender.py (Core ML models)
├── app.py (Streamlit UI)
├── requirements.txt
└── README.md
        """, language='bash')

if __name__ == "__main__":
    main()
