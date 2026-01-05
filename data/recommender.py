import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os
from datetime import datetime


class MovieDataProcessor:
    """Handle data loading, preprocessing, and exploration"""
    
    def __init__(self, movies_path, ratings_path):
        self.movies_path = movies_path
        self.ratings_path = ratings_path
        self.movies_df = None
        self.ratings_df = None
        self.merged_df = None
        self.genre_list = []
        
    def load_data(self):
        """Load movies and ratings CSV files"""
        print("📂 Loading datasets...")
        self.movies_df = pd.read_csv(self.movies_path)
        self.ratings_df = pd.read_csv(self.ratings_path)
        print(f"✅ Movies loaded: {len(self.movies_df)} movies")
        print(f"✅ Ratings loaded: {len(self.ratings_df)} ratings")
        return self.movies_df, self.ratings_df
    
    def preprocess_genres(self):
        """One-hot encode genres"""
        print("\n🎬 Processing genres...")
        
        # Split genres and create one-hot encoding
        genres_split = self.movies_df['genres'].str.split('|')
        all_genres = set()
        for genres in genres_split:
            all_genres.update(genres)
        
        self.genre_list = sorted(list(all_genres))
        
        # One-hot encode
        genre_matrix = pd.DataFrame(0, 
                                   index=self.movies_df.index, 
                                   columns=self.genre_list)
        
        for idx, genres in enumerate(genres_split):
            for genre in genres:
                if genre != '(no genres listed)':
                    genre_matrix.loc[idx, genre] = 1
        
        # Combine with movies dataframe
        self.movies_df = pd.concat([self.movies_df, genre_matrix], axis=1)
        print(f"✅ {len(self.genre_list)} unique genres identified")
        print(f"✅ Genres: {', '.join(self.genre_list[:10])}...")
        
        return self.movies_df, self.genre_list
    
    def merge_data(self):
        """Merge movies and ratings"""
        print("\n🔗 Merging datasets...")
        self.merged_df = self.ratings_df.merge(
            self.movies_df, 
            on='movieId', 
            how='left'
        )
        print(f"✅ Merged dataset shape: {self.merged_df.shape}")
        return self.merged_df
    
    def get_statistics(self):
        """Get dataset statistics"""
        stats = {
            'n_users': self.ratings_df['userId'].nunique(),
            'n_movies': self.ratings_df['movieId'].nunique(),
            'n_ratings': len(self.ratings_df),
            'rating_min': self.ratings_df['rating'].min(),
            'rating_max': self.ratings_df['rating'].max(),
            'rating_mean': self.ratings_df['rating'].mean(),
            'sparsity': 1 - (len(self.ratings_df) / 
                           (self.ratings_df['userId'].nunique() * 
                            self.ratings_df['movieId'].nunique()))
        }
        return stats
    
    def get_user_item_matrix(self):
        """Create user-item rating matrix"""
        print("\n📊 Creating user-item matrix...")
        user_item_matrix = self.ratings_df.pivot_table(
            index='userId',
            columns='movieId',
            values='rating',
            fill_value=0
        )
        print(f"✅ User-item matrix shape: {user_item_matrix.shape}")
        print(f"✅ Sparsity: {(user_item_matrix == 0).sum().sum() / (user_item_matrix.shape[0] * user_item_matrix.shape[1]) * 100:.2f}%")
        return user_item_matrix


class CollaborativeFilteringRecommender:
    """Collaborative Filtering using SVD"""
    
    def __init__(self, n_factors=20, learning_rate=0.01, n_epochs=100, reg=0.01):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.reg = reg
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
        
    def fit(self, user_item_matrix):
        """Train collaborative filtering model using SGD"""
        print(f"\n🤖 Training Collaborative Filtering (SVD)...")
        print(f"   Factors: {self.n_factors}, Epochs: {self.n_epochs}")
        
        n_users, n_items = user_item_matrix.shape
        
        # Initialize factors randomly
        np.random.seed(42)
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        self.global_mean = user_item_matrix.values[user_item_matrix.values > 0].mean()
        
        # SGD training
        for epoch in range(self.n_epochs):
            rmse = 0
            count = 0
            
            for u in range(n_users):
                for i in range(n_items):
                    if user_item_matrix.iloc[u, i] > 0:
                        # Predict
                        pred = (self.global_mean + 
                               self.user_bias[u] + 
                               self.item_bias[i] + 
                               np.dot(self.user_factors[u], self.item_factors[i]))
                        
                        # Error
                        err = user_item_matrix.iloc[u, i] - pred
                        rmse += err ** 2
                        count += 1
                        
                        # Update biases
                        self.user_bias[u] += self.learning_rate * (err - self.reg * self.user_bias[u])
                        self.item_bias[i] += self.learning_rate * (err - self.reg * self.item_bias[i])
                        
                        # Update factors
                        self.user_factors[u] += self.learning_rate * (err * self.item_factors[i] - self.reg * self.user_factors[u])
                        self.item_factors[i] += self.learning_rate * (err * self.user_factors[u] - self.reg * self.item_factors[i])
            
            rmse = np.sqrt(rmse / count) if count > 0 else 0
            if (epoch + 1) % 20 == 0:
                print(f"   Epoch {epoch + 1}/{self.n_epochs} - RMSE: {rmse:.4f}")
        
        print("✅ Collaborative Filtering model trained!")
        return self
    
    def predict(self, user_id, n_users, n_items):
        """Predict ratings for all items for a user"""
        predictions = []
        for i in range(n_items):
            if user_id < n_users:
                pred = (self.global_mean + 
                       self.user_bias[user_id] + 
                       self.item_bias[i] + 
                       np.dot(self.user_factors[user_id], self.item_factors[i]))
                predictions.append(np.clip(pred, 0, 5))
            else:
                predictions.append(self.global_mean)
        return np.array(predictions)


class ContentBasedRecommender:
    """Content-Based Filtering using Genre similarity"""
    
    def __init__(self):
        self.genre_matrix = None
        self.similarity_matrix = None
        
    def fit(self, movies_df, genre_columns):
        """Build content-based model"""
        print("\n🎯 Training Content-Based Recommender...")
        
        # Extract genre matrix
        self.genre_matrix = movies_df[genre_columns].values.astype(float)
        
        # Compute cosine similarity between movies
        self.similarity_matrix = cosine_similarity(self.genre_matrix)
        
        print(f"✅ Genre matrix shape: {self.genre_matrix.shape}")
        print(f"✅ Similarity matrix computed")
        return self
    
    def recommend_similar(self, movie_id, n_recommendations=5, movie_ids=None):
        """Find similar movies based on genres"""
        if movie_id >= len(self.similarity_matrix):
            return []
        
        similarities = self.similarity_matrix[movie_id]
        # Get top similar movies (excluding the movie itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_recommendations+1]
        return similar_indices.tolist()


class HybridRecommender:
    """Hybrid Recommender combining CF and Content-based"""
    
    def __init__(self, cf_weight=0.6, cb_weight=0.4):
        self.cf_model = None
        self.cb_model = None
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.movies_df = None
        self.ratings_df = None
        self.user_item_matrix = None
        self.genre_columns = None
        
    def fit(self, movies_df, ratings_df, user_item_matrix, genre_columns):
        """Train hybrid model"""
        print("\n🚀 Training Hybrid Recommender System...")
        
        self.movies_df = movies_df
        self.ratings_df = ratings_df
        self.user_item_matrix = user_item_matrix
        self.genre_columns = genre_columns
        
        # Train CF
        self.cf_model = CollaborativeFilteringRecommender(n_factors=15, n_epochs=50)
        self.cf_model.fit(user_item_matrix)
        
        # Train CB
        self.cb_model = ContentBasedRecommender()
        self.cb_model.fit(movies_df, genre_columns)
        
        print("\n✅ Hybrid model ready!")
        return self
    
    def recommend(self, user_id, n_recommendations=10, exclude_watched=True):
        """Get hybrid recommendations for user"""
        n_users, n_items = self.user_item_matrix.shape
        
        # Get CF predictions
        cf_predictions = self.cf_model.predict(user_id, n_users, n_items)
        
        # Normalize CF predictions
        cf_norm = (cf_predictions - cf_predictions.min()) / (cf_predictions.max() - cf_predictions.min() + 1e-9)
        
        # Get user's rated movies
        if exclude_watched and user_id < n_users:
            watched = self.user_item_matrix.iloc[user_id]
            watched_indices = watched[watched > 0].index.tolist()
        else:
            watched_indices = []
        
        # Get user's preferred genres from rated movies
        user_genre_preference = np.zeros(len(self.genre_columns))
        if user_id < n_users:
            for movie_id in watched_indices:
                if movie_id < len(self.movies_df):
                    for i, genre in enumerate(self.genre_columns):
                        user_genre_preference[i] += self.movies_df[genre].iloc[movie_id]
        
        # Normalize genre preference
        if user_genre_preference.sum() > 0:
            user_genre_preference = user_genre_preference / user_genre_preference.sum()
        
        # Content-based score using genre preference
        cb_scores = np.dot(self.cb_model.genre_matrix, user_genre_preference)
        cb_norm = (cb_scores - cb_scores.min()) / (cb_scores.max() - cb_scores.min() + 1e-9)
        
        # Hybrid score
        hybrid_scores = self.cf_weight * cf_norm + self.cb_weight * cb_norm
        
        # Exclude watched movies
        hybrid_scores[watched_indices] = -np.inf
        
        # Get top-N recommendations
        top_indices = np.argsort(hybrid_scores)[::-1][:n_recommendations]
        
        recommendations = []
        for idx in top_indices:
            if idx < len(self.movies_df):
                movie_data = self.movies_df.iloc[idx]
                recommendations.append({
                    'movieId': int(movie_data['movieId']),
                    'title': movie_data['title'],
                    'genres': movie_data['genres'],
                    'cf_score': float(cf_norm[idx]),
                    'cb_score': float(cb_norm[idx]),
                    'hybrid_score': float(hybrid_scores[idx]),
                    'confidence': float(hybrid_scores[idx])
                })
        
        return recommendations
    
    def get_user_stats(self, user_id):
        """Get user's rating statistics"""
        n_users = self.user_item_matrix.shape[0]
        
        if user_id >= n_users:
            return None
        
        watched = self.user_item_matrix.iloc[user_id]
        watched_ratings = watched[watched > 0]
        
        if len(watched_ratings) == 0:
            return None
        
        stats = {
            'n_movies_rated': len(watched_ratings),
            'avg_rating': float(watched_ratings.mean()),
            'min_rating': float(watched_ratings.min()),
            'max_rating': float(watched_ratings.max()),
            'top_rated': int(watched_ratings.idxmax())
        }
        
        return stats
    
    def save_model(self, filepath='models/hybrid_recommender.pkl'):
        """Save trained model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"✅ Model saved to {filepath}")
    
    @staticmethod
    def load_model(filepath='models/hybrid_recommender.pkl'):
        """Load trained model"""
        model = joblib.load(filepath)
        print(f"✅ Model loaded from {filepath}")
        return model
