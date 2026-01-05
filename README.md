# 🎬 Hybrid Movie Recommendation System

> A production-ready recommendation engine combining Collaborative Filtering & Content-Based Filtering with an interactive Streamlit UI.


## 📌 Overview

This project implements an **end-to-end hybrid recommendation system** that predicts which movies a user will likely enjoy based on:

1. **Collaborative Filtering (60%)** - What similar users liked
2. **Content-Based Filtering (40%)** - Movie genre similarity

### Key Capabilities

- ✅ Personalized movie recommendations for any user
- ✅ Real-time analytics dashboard with visualizations
- ✅ User profile analysis and rating statistics
- ✅ Movie search and information lookup
- ✅ Scalable ML pipeline architecture
- ✅ Production-ready code with caching optimization

## 🎯 Features

### 🎯 Recommendation Engine
- Hybrid scoring combining CF + CB
- Top-N recommendations with confidence scores
- Automatic exclusion of already-watched movies
- Cold-start handling through content-based fallback

### 📊 Analytics Dashboard
- Dataset overview (users, movies, ratings)
- Rating distribution visualization
- Top-rated movies ranking
- Genre popularity analysis
- User activity patterns

### 👤 User Profiles
- Rating statistics (avg, min, max)
- Watched movies list
- Preference analysis
- Personalized insights

### 🎬 Movie Information
- Movie search functionality
- Genre metadata
- Rating distribution
- User feedback statistics

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- 4GB RAM minimum
- Virtual environment (recommended)

### Installation

```bash
# 1. Clone or create project
mkdir movie-recommender
cd movie-recommender

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Prepare data
mkdir data
# Place movies.csv and ratings.csv in data/ folder

# 5. Run application
streamlit run app.py
```

The app will open at `http://localhost:8501` 🎉

## 📁 Project Structure

```
movie-recommender/
├── data/
│   ├── movies.csv              # Movie metadata
│   └── ratings.csv             # User ratings
├── models/
│   └── hybrid_recommender.pkl  # Trained model (generated)
├── recommender.py              # Core ML models (350+ lines)
├── app.py                      # Streamlit UI (500+ lines)
├── requirements.txt            # Dependencies
├── SETUP_GUIDE.md             # Detailed setup instructions
└── README.md                   # This file
```

## 🔧 Core Components

### 1. MovieDataProcessor
Handles data loading and preprocessing:
```python
processor = MovieDataProcessor('data/movies.csv', 'data/ratings.csv')
movies_df, ratings_df = processor.load_data()
movies_df, genre_list = processor.preprocess_genres()
user_item_matrix = processor.get_user_item_matrix()
```

**Functions:**
- `load_data()` - Load CSV files
- `preprocess_genres()` - One-hot encode genres
- `merge_data()` - Combine movies and ratings
- `get_statistics()` - Dataset stats
- `get_user_item_matrix()` - Create sparse matrix

### 2. CollaborativeFilteringRecommender
SVD-based matrix factorization:
```python
cf_model = CollaborativeFilteringRecommender(n_factors=15, n_epochs=50)
cf_model.fit(user_item_matrix)
predictions = cf_model.predict(user_id, n_users, n_items)
```

**Algorithm:**
- Stochastic Gradient Descent (SGD)
- User and item factor matrices
- Bias terms for users and items
- L2 regularization

### 3. ContentBasedRecommender
Genre similarity matching:
```python
cb_model = ContentBasedRecommender()
cb_model.fit(movies_df, genre_columns)
similar_movies = cb_model.recommend_similar(movie_id, n=5)
```

**Algorithm:**
- Genre one-hot encoding
- Cosine similarity computation
- Efficient similarity lookups

### 4. HybridRecommender
Combines both approaches:
```python
recommender = HybridRecommender(cf_weight=0.6, cb_weight=0.4)
recommender.fit(movies_df, ratings_df, user_item_matrix, genres)
recommendations = recommender.recommend(user_id, n=10)
```

## 📊 Data Format

### movies.csv
```
movieId,title,genres
1,Toy Story (1995),Adventure|Animation|Children|Comedy|Fantasy
2,Jumanji (1995),Adventure|Children|Fantasy
```

### ratings.csv
```
userId,movieId,rating,timestamp
1,1,4.0,964982703
1,3,4.0,964981247
```

## 🎨 User Interface

### Streamlit Tabs

**Tab 1: 🎯 Recommendations**
- Select user ID (slider)
- Choose number of recommendations
- View results with:
  - Movie title
  - Genres
  - CF Score (0-1)
  - CB Score (0-1)
  - Overall Score

**Tab 2: 📈 Analytics**
- Dataset statistics cards
- Rating distribution histogram
- Ratings per user distribution
- Top 15 highest-rated movies
- Genre popularity bar chart

**Tab 3: 👤 User Profile**
- User statistics (movies rated, avg rating, etc.)
- Watched movies table
- Rating distribution for specific user

**Tab 4: 🎬 Movie Information**
- Movie search dropdown
- Movie details (title, genres)
- Rating statistics
- Rating distribution histogram

**Tab 5: ℹ️ About**
- System explanation
- Algorithm details
- Technologies used
- Architecture diagram

## 🧠 Algorithms

### Collaborative Filtering (SVD)

```
Initialization:
  User Factors: N_users × 15 (random normal)
  Item Factors: N_items × 15 (random normal)
  User Biases: N_users × 1 (zeros)
  Item Biases: N_items × 1 (zeros)

For each epoch (50 total):
  For each rating (u, i, r):
    Predict: r_pred = mean + b_u + b_i + u_factors · i_factors
    Error: e = r - r_pred
    
    Update biases:
      b_u ← b_u + lr * (e - λ * b_u)
      b_i ← b_i + lr * (e - λ * b_i)
    
    Update factors:
      u_factors ← u_factors + lr * (e * i_factors - λ * u_factors)
      i_factors ← i_factors + lr * (e * u_factors - λ * i_factors)
```

**Parameters:**
- Factors: 15 (latent dimensions)
- Learning Rate: 0.01
- Regularization: 0.01
- Epochs: 50
- Loss: RMSE

### Content-Based (Cosine Similarity)

```
Genre Matrix: N_movies × N_genres (one-hot encoded)

Similarity Matrix:
  sim[i][j] = cosine_similarity(genre_i, genre_j)
              = (genre_i · genre_j) / (||genre_i|| * ||genre_j||)

User Preference:
  user_genres = Σ genre[movie] for movie in user_rated_movies
  user_genres = normalize(user_genres)

Movie Score:
  score[movie] = genre[movie] · user_genres
```

### Hybrid Combination

```
Final_Score[movie] = 0.6 × CF_Score[movie] + 0.4 × CB_Score[movie]

Ranking:
  1. Normalize both scores to [0, 1]
  2. Compute weighted combination
  3. Filter out already-rated movies
  4. Sort by score descending
  5. Return top-N
```

## 📈 Performance Metrics

The system evaluates recommendations using:

| Metric | Formula | Range | Interpretation |
|--------|---------|-------|-----------------|
| RMSE | √(Σ(actual - predicted)²/n) | 0-5 | Lower is better |
| Precision@K | relevant_items / K | 0-1 | % of top-K that were good |
| Recall@K | relevant_items / total_relevant | 0-1 | % of good items found |
| NDCG@K | DCG@K / iDCG@K | 0-1 | Ranking quality |
| Coverage | unique_items_recommended / total_items | 0-1 | % of catalog recommended |
| Diversity | 1 - avg_similarity(recommendations) | 0-1 | Variety of genres |

## 🔌 API Usage

### Get Recommendations
```python
from recommender import HybridRecommender

# Load model
recommender = HybridRecommender.load_model('models/hybrid_recommender.pkl')

# Get recommendations
recommendations = recommender.recommend(
    user_id=5,
    n_recommendations=10,
    exclude_watched=True
)

for rec in recommendations:
    print(f"{rec['title']} - Score: {rec['confidence']:.3f}")
```

### Get User Statistics
```python
stats = recommender.get_user_stats(user_id=5)
print(f"Movies rated: {stats['n_movies_rated']}")
print(f"Average rating: {stats['avg_rating']:.2f}")
```

### Save and Load Model
```python
# Save after training
recommender.save_model('models/my_model.pkl')

# Load later
loaded_recommender = HybridRecommender.load_model('models/my_model.pkl')
```

## 🎓 How It Works (Step-by-Step)

### 1. Data Loading
- Load movies.csv (title, genres)
- Load ratings.csv (user-item-rating tuples)
- Validate and handle missing data

### 2. Feature Engineering
- One-hot encode genres
- Create user-item interaction matrix
- Compute basic statistics (sparsity, coverage)

### 3. Model Training
```
Collaborative Filtering:
  Train SVD on user-item matrix (50 epochs)
  Learn user and item embeddings

Content-Based:
  Compute genre similarity matrix
  Build genre preference profiles

Hybrid:
  Combine CF predictions + CB scores
  Tune weights (0.6 CF, 0.4 CB)
```

### 4. Recommendation Generation
```
For User U:
  1. Get CF predictions for all items
  2. Normalize CF scores (0-1)
  3. Compute user's genre preference
  4. Score all items using CB
  5. Normalize CB scores (0-1)
  6. Compute hybrid: 0.6*CF + 0.4*CB
  7. Filter watched movies
  8. Rank by hybrid score
  9. Return top-10
```

## 🐛 Common Issues

### Issue: Slow first run
**Cause:** Model training on first run  
**Solution:** Normal! Streamlit caches results. Subsequent runs are instant.

### Issue: "FileNotFoundError"
**Cause:** CSV files not in `data/` folder  
**Solution:** Create `data/` folder and place CSV files there

### Issue: Out of memory
**Cause:** Large dataset  
**Solution:** Reduce dataset size or decrease model factors

### Issue: All recommendations the same
**Cause:** Low CF weight or small user history  
**Solution:** Increase CB_weight or check user has rated movies

## 🚀 Deployment

### Streamlit Cloud (Recommended)
```bash
# Push to GitHub, deploy via streamlit.io/cloud
```

### Local Development
```bash
streamlit run app.py
```

### Production Server
```bash
# Using Gunicorn with Streamlit
pip install streamlit gunicorn
gunicorn --workers 4 'streamlit.cli:_main_run_clicker([])'
```

## 🙏 Acknowledgments

- MovieLens dataset inspiration
- Scikit-learn for ML algorithms
- Streamlit for interactive UI
- Python ecosystem


**Built with ❤️ using Python, ML, and Streamlit**

*Last Updated: January 2026*
