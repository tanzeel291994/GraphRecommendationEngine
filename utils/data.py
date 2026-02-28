"""Shared data loading and graph construction for all experiment notebooks."""

import os
import ssl
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
import torch_geometric.transforms as T
from torch_geometric.transforms import RandomLinkSplit
from sentence_transformers import SentenceTransformer


def download_movielens(data_dir="data"):
    """Download MovieLens-Small dataset if not already present."""
    ml_dir = os.path.join(data_dir, "ml-latest-small")
    zip_path = os.path.join(data_dir, "ml-latest-small.zip")

    if not os.path.exists(ml_dir):
        os.makedirs(data_dir, exist_ok=True)
        url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
        print(f"Downloading MovieLens-Small from {url}...")
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(url, context=ssl_context) as response:
            with open(zip_path, 'wb') as f:
                f.write(response.read())
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(data_dir)
        os.remove(zip_path)
        print("Download complete!")
    else:
        print("Dataset already exists.")

    return ml_dir


def load_movielens_graph(data_dir="data", rating_threshold=4.0, seed=42):
    """Load MovieLens-Small and build a HeteroData bipartite graph.

    Returns:
        data: HeteroData graph
        metadata: dict with ratings_df, movies_df, movie_features, id mappings, etc.
    """
    ml_dir = download_movielens(data_dir)

    ratings_df = pd.read_csv(os.path.join(ml_dir, "ratings.csv"))
    movies_df = pd.read_csv(os.path.join(ml_dir, "movies.csv"))

    # Filter to positive interactions
    positive_ratings = ratings_df[ratings_df['rating'] >= rating_threshold].copy()

    # Create contiguous ID mappings
    unique_user_ids = sorted(positive_ratings['userId'].unique())
    unique_movie_ids = sorted(positive_ratings['movieId'].unique())

    user_id_map = {uid: i for i, uid in enumerate(unique_user_ids)}
    movie_id_map = {mid: i for i, mid in enumerate(unique_movie_ids)}
    idx_to_user = {i: uid for uid, i in user_id_map.items()}
    idx_to_movie = {i: mid for mid, i in movie_id_map.items()}

    num_users = len(unique_user_ids)
    num_movies = len(unique_movie_ids)

    # Generate movie features using sentence-transformers
    print("Loading sentence-transformer model...")
    st_model = SentenceTransformer('all-MiniLM-L6-v2')

    movie_info = movies_df.set_index('movieId')
    movie_texts = []
    for mid in unique_movie_ids:
        if mid in movie_info.index:
            row = movie_info.loc[mid]
            title = row['title']
            genres = row['genres'].replace('|', ', ')
            movie_texts.append(f"{title} | {genres}")
        else:
            movie_texts.append("Unknown Movie")

    print(f"Encoding {len(movie_texts)} movie descriptions...")
    movie_features = st_model.encode(movie_texts, show_progress_bar=True, batch_size=256)
    movie_features = torch.tensor(movie_features, dtype=torch.float)

    # Build HeteroData graph
    data = HeteroData()
    data['user'].x = torch.arange(num_users)
    data['user'].num_nodes = num_users
    data['movie'].x = movie_features
    data['movie'].num_nodes = num_movies

    src = torch.tensor([user_id_map[uid] for uid in positive_ratings['userId']], dtype=torch.long)
    dst = torch.tensor([movie_id_map[mid] for mid in positive_ratings['movieId']], dtype=torch.long)
    data['user', 'rates', 'movie'].edge_index = torch.stack([src, dst], dim=0)

    # Add reverse edges for message passing
    data = T.ToUndirected()(data)

    print(f"\nGraph: {num_users} users, {num_movies} movies, {len(positive_ratings)} edges")

    metadata = {
        'ratings_df': ratings_df,
        'movies_df': movies_df,
        'positive_ratings': positive_ratings,
        'movie_features': movie_features,
        'movie_texts': movie_texts,
        'user_id_map': user_id_map,
        'movie_id_map': movie_id_map,
        'idx_to_user': idx_to_user,
        'idx_to_movie': idx_to_movie,
        'num_users': num_users,
        'num_movies': num_movies,
    }

    return data, metadata


def get_splits(data, seed=42, num_val=0.05, num_test=0.1):
    """Split edges into train/val/test for link prediction.

    Uses a fixed seed for reproducibility across all experiments.

    Returns:
        train_data, val_data, test_data
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    transform = RandomLinkSplit(
        num_val=num_val,
        num_test=num_test,
        neg_sampling_ratio=1.0,
        add_negative_train_samples=True,
        edge_types=('user', 'rates', 'movie'),
        rev_edge_types=('movie', 'rev_rates', 'user'),
    )

    train_data, val_data, test_data = transform(data)

    pos_train = (train_data['user', 'rates', 'movie'].edge_label == 1).sum().item()
    pos_val = (val_data['user', 'rates', 'movie'].edge_label == 1).sum().item()
    pos_test = (test_data['user', 'rates', 'movie'].edge_label == 1).sum().item()
    print(f"Splits: train={pos_train*2} (pos+neg), val={pos_val*2}, test={pos_test*2}")

    return train_data, val_data, test_data
