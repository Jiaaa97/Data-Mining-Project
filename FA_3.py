import time
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from scipy.sparse import csr_matrix, spmatrix
from typing import Dict, Tuple, List, Set
from tqdm import tqdm


class NetflixLSH:
    def __init__(self, rows_per_band: int = 7, n_bands: int = 89, seed: int = 1128, plot = True):
        """LSH algorithm for Netflix similarity search"""
        print(f"Setting seed: {seed}")
        np.random.seed(seed)
        self.rows_per_band = rows_per_band
        self.n_bands = n_bands
        self.n_hash = self.rows_per_band * self.n_bands
        self.n_users = 0
        self.n_items = 0
        self.rating_matrix: spmatrix = None
        self.sim_pairs: Dict[int, Set] = defaultdict(set)
        self.sim_pairs_above_threshold: List[Tuple[int, int]] = []
        self.plot = plot

    def load_and_preprocess_data(self, data_path):
        """Load and preprocess data"""
        print("Loading data...")
        data = np.load(data_path)

        self.n_users = data[:, 0].max()
        self.n_items = data[:, 1].max()

        data[:, 0] -= 1
        data[:, 1] -= 1
        data[:, 2] = 1

        self.rating_matrix = csr_matrix(
                   (data[:, 2], (data[:, 0], data[:, 1])),
                   shape=(self.n_users, self.n_items)
                   )
        
        print(f"Matrix shape: {self.rating_matrix.shape}")
        print(f"Sparsity: {self.rating_matrix.nnz / (self.n_users * self.n_items):.4%}")

        if self.plot:
            #rating distributions
            ratings_per_user = np.array(self.rating_matrix.sum(axis=1)).flatten()
            ratings_per_movie = np.array(self.rating_matrix.sum(axis=0)).flatten()

            # ratings per user and per movie
            fig, axes = plt.subplots(2, 2, figsize=(18, 14))
            palette = sns.color_palette("husl", 8)

            sns.histplot(ratings_per_user, bins=100, ax=axes[0, 0], color=palette[0])
            axes[0, 0].set_title("Movies Rated per User (Linear Scale)")
            axes[0, 0].set_xlabel("Number of Movies")
            axes[0, 0].set_ylabel("Number of Users")

            sns.histplot(ratings_per_movie, bins=100, ax=axes[0, 1], color=palette[1])
            axes[0, 1].set_title("Users per Movie (Linear Scale)")
            axes[0, 1].set_xlabel("Number of Users")
            axes[0, 1].set_ylabel("Number of Movies")

            # ratings per user and per movie with log scales
            sns.histplot(ratings_per_user, bins=100, ax=axes[1, 0], color=palette[2], log_scale=(True, False))
            axes[1, 0].set_title("Movies Rated per User (Log Scale)")
            axes[1, 0].set_xlabel("Number of Movies (Log Scale)")
            axes[1, 0].set_ylabel("Number of Users")

            sns.histplot(ratings_per_movie, bins=100, ax=axes[1, 1], color=palette[3], log_scale=(True, False))
            axes[1, 1].set_title("Users per Movie (Log Scale)")
            axes[1, 1].set_xlabel("Number of Users (Log Scale)")
            axes[1, 1].set_ylabel("Number of Movies")

            plt.tight_layout()
            plt.show()

    def compute_signatures(self):
        """Compute minhash signatures using permutations"""
        start_time = time.time()

        signature = np.empty((self.n_hash, self.n_users), dtype = int)
        permutation_matrix = np.empty((self.n_hash, self.n_items), dtype = int)
        for i_hash in range(self.n_hash):
            permutation_matrix[i_hash] = np.random.permutation(self.n_items)
        for i_user in tqdm(range(self.n_users), desc = "Computing signatures"):
            signature[:, i_user] = np.min(permutation_matrix[:, self.rating_matrix[i_user].indices], axis = 1)

        print(f"Signature computation took {time.time() - start_time:.2f}s")
        
        if self.plot:
            # A sample of the signature matrix
            sample_size = min(500, self.n_users)
            fig, ax = plt.subplots(figsize=(12, 8))
            sns.heatmap(signature[:, :sample_size], cmap='viridis', ax=ax)
            ax.set_title("Heatmap of Minhash Signatures (Sample of Users)")
            ax.set_xlabel("User ID")
            ax.set_ylabel("Signature Index")
            plt.show()

        return signature 
    
    def lsh_search(self, signature):
        """LSH search implementation"""

        print("Performing LSH search...")
        start_time = time.time()

        for i in tqdm(range(0, self.n_hash, self.rows_per_band), desc = "Processing bands"):
            buckets = defaultdict(list) 
            band = signature[i:(i + self.rows_per_band), :]
            for idx_user in range(self.n_users):
                buckets[band[:, idx_user].tobytes()].append(idx_user)
            for bucket_label in list(buckets.keys()):
                bucket = buckets.pop(bucket_label)
                if len(bucket) > 1:
                    for pair in combinations(bucket, 2):
                        pair = tuple(sorted(pair))
                        self.sim_pairs[pair[0]].add(pair[1])

        print(f"The LSH search took {time.time() - start_time:.2f}s")
        
    def validate_sim_pairs(self, threshold):
        """Validatiing the candidate pairs by calculating the Jaccard Similarity"""
        print(f"Validating candidate pairs with Jaccard similarity...")
        start_time = time.time()
        
        print("Restructuring data set...")
        user_items = np.array([self.rating_matrix[user_id].indices for user_id in tqdm(range(self.n_users))], dtype = object)

        count = 0 
        sim_scores= []
        for u1, u2s in tqdm(self.sim_pairs.items(), desc = "Validating"):
            for u2 in u2s:
                count += 1
                js = jaccard_similarity(user_items[u1], user_items[u2])
                if js > threshold:
                    self.sim_pairs_above_threshold.append((u1, u2))
                    sim_scores.append(js)
        
        print(f"The validation took {time.time() - start_time:.2f}s")
        print(f"There are {count} candidate pairs, {len(self.sim_pairs_above_threshold)} pairs above the threshold.")
        
        if self.plot:  
            # Jaccard similarities with threshold line
            fig, ax = plt.subplots(figsize=(10, 7))
            palette = sns.color_palette("husl", 8)
            sns.scatterplot(sorted(sim_scores), ax=ax, color=palette[6])
            ax.set_title("828 pairs with JS > 0.5")
            ax.set_xlabel("Most similar pairs")
            ax.set_ylabel("Jaccard Similarity")
            ax.legend()
            plt.show()
        
        
    def save_sim_pairs(self, output_path):
        with open(output_path, 'w') as f:
            for u1, u2 in self.sim_pairs_above_threshold:
                f.write(f"{str(u1 + 1)};{str(u2 + 1)}\n")


def jaccard_similarity(arr1, arr2):
    intersection = np.intersect1d(arr1, arr2, assume_unique = True)
    return intersection.size / (arr1.size + arr2.size - intersection.size)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("seed", type = int, help = "a random seed")
    args = parser.parse_args()

    start_time = time.time()

    DATA_PATH = 'user_movie_rating.npy'
    OUTPUT_PATH = 'result.txt'
    THRESHOLD = 0.5

    r = 6   
    b = 45

    lsh = NetflixLSH(r, b, seed = args.seed, plot = False)
    lsh.load_and_preprocess_data(DATA_PATH)
    lsh.lsh_search(lsh.compute_signatures())
    lsh.validate_sim_pairs(THRESHOLD)
    lsh.save_sim_pairs(OUTPUT_PATH)

    print(f"The total runtime is {time.time() - start_time:.2f}s")
