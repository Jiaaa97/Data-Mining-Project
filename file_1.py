import time
import numpy as np
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from typing import Dict, Tuple, List, Set
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import psutil
import os
import time

palette = [
    '#3357FF',  # Bright Blue
    '#F1C40F',  # Yellow
    '#3498DB',  # Sky Blue
    '#F39C12',  # Orange
    '#1ABC9C'  # Aquae
]
class NetflixLSH:
    def __init__(self, rows_per_band: int = 7, n_bands: int = 89, seed: int = 1128):
        """LSH algorithm for Netflix similarity search"""
        np.random.seed(seed)
        self.rows_per_band = rows_per_band
        self.n_bands = n_bands
        self.n_hash = self.rows_per_band * self.n_bands
        self.n_users = 0
        self.n_items = 0
        self.user_items: List[np.ndarray] = []
        self.signature: np.ndarray = None
        self.sim_pairs: Dict[int, Set] = defaultdict(set)
        self.sim_pairs_above_threshold: List[Tuple[int, int]] = []

    def load_and_preprocess_data(self, data_path):
        """Load and preprocess data"""
        print("Loading data...")
        data = np.load(data_path)

        self.n_users = data[:, 0].max()
        self.n_items = data[:, 1].max()

        data[:, 0] -= 1  # Adjust indexing (start at 0)
        data[:, 1] -= 1

        _, user_idx_counts = np.unique(data[:, 0], return_counts=True)
        idx_user_slicing = np.concatenate(([0], np.cumsum(user_idx_counts)))
        self.user_items = [data[idx_user_slicing[i]:idx_user_slicing[i + 1], 1] for i in range(self.n_users)]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        user_movie_counts = np.unique(data[:, 0], return_counts=True)[1]
        movie_user_counts = np.unique(data[:, 1], return_counts=True)[1]
        sns.histplot(user_movie_counts, bins=50, ax=ax1, color=palette[0])
        ax1.set_title("Movies per User")
        ax1.set_xlabel("Number of Movies")
        
        sns.histplot(movie_user_counts, bins=50, ax=ax2, color=palette[1])
        ax2.set_title("Users per Movie")
        ax2.set_xlabel("Number of Users")

        plt.tight_layout()
        plt.show()

    def compute_signatures(self):
        """Compute minhash signatures using permutations"""
        self.signature = np.empty((self.n_hash, self.n_users), dtype=int)
        permutation_matrix = np.empty((self.n_hash, self.n_items), dtype=int)
        for i_hash in range(self.n_hash):
            permutation_matrix[i_hash] = np.random.permutation(self.n_items)
        for i_user in tqdm(range(self.n_users), desc="Computing signatures"):
            self.signature[:, i_user] = np.min(permutation_matrix[:, self.user_items[i_user]], axis=1)

    
    def jaccard_similarity(self,arr1, arr2):
        """Calculate Jaccard Similarity"""
        arr1 = np.asarray(arr1)
        arr2 = np.asarray(arr2)
    
        intersection = np.intersect1d(arr1, arr2, assume_unique=True)
        union_size = arr1.size + arr2.size - intersection.size
    
        return intersection.size / union_size if union_size > 0 else 0
    
    def lsh_search(self):
        """LSH search implementation"""
        print("Performing LSH search...")
        start_time = time.time()

        self.compute_signatures()
        for i in tqdm(range(0, self.n_hash, self.rows_per_band), desc="Processing bands"):
            buckets = defaultdict(list)
            band = self.signature[i:(i + self.rows_per_band), :]
            for idx_user in range(self.n_users):
                buckets[band[:, idx_user].tobytes()].append(idx_user)
            bucket_sizes = []
            similarities = []
            for bucket_label, bucket in buckets.items():
                bucket_sizes.append(len(bucket))
                #bucket = buckets.pop(bucket_label)
                if len(bucket) > 1:
                    for pair in combinations(bucket, 2):
                        pair = tuple(sorted(pair))
                        self.sim_pairs[pair[0]].add(pair[1])

                        sims = self.jaccard_similarity(pair[0], pair[1])
                        similarities.append(sims)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        sns.histplot(bucket_sizes, bins=50, ax=ax1, color=palette[3])
        ax1.set_title("Bucket Sizes")
        ax1.set_xlabel("Size")

        sns.histplot(similarities, bins=50, ax=ax2, color=palette[4])
        ax2.set_title("Jaccard Similarities")
        ax2.set_xlabel("Similarity")

        plt.tight_layout()
        plt.show()

        print(f"The LSH search took {time.time() - start_time:.2f}s")

    def validate_sim_pairs(self, threshold):
        """Validating the candidate pairs by calculating the Jaccard Similarity"""
        print("Validating candidate pairs with Jaccard similarity...")
        start_time = time.time()

        for u1, u2s in tqdm(self.sim_pairs.items(), desc="Validating"):
            for u2 in u2s:
                js = self.jaccard_similarity(self.user_items[u1], self.user_items[u2])
                if js > threshold:
                    self.sim_pairs_above_threshold.append((u1, u2))

        print(f"The validation took {time.time() - start_time:.2f}s")
        print(f"{len(self.sim_pairs_above_threshold)} pairs above the threshold.")
        

    def save_sim_pairs(self, output_path):
        """Save similar pairs above the threshold to a file"""
        with open(output_path, 'w') as f:
            for u1, u2 in self.sim_pairs_above_threshold:
                f.write(f"{u1 + 1},{u2 + 1}\n")
        print(f"Saved results to {output_path}")




def enforce_memory_limit(limit_gb):
    """Monitors memory usage and terminates the process if it exceeds the limit."""
    process = psutil.Process(os.getpid())
    limit_bytes = limit_gb * 1024**3  # Convert GB to bytes

    while True:
        mem_usage = process.memory_info().rss  # Resident memory usage in bytes
        if mem_usage > limit_bytes:
            print(f"Memory limit exceeded: {mem_usage / (1024**3):.2f} GB > {limit_gb} GB")
            os._exit(1)  # Forcefully exit the program
        time.sleep(1)  # Check memory usage every second


if __name__ == "__main__":
    import threading

    # Start memory monitor (soft limit equivalent to 5 GB)
    memory_limit_gb = 5
    monitor_thread = threading.Thread(target=enforce_memory_limit, args=(memory_limit_gb,), daemon=True)
    monitor_thread.start()

    # Argument Parser
    parser = ArgumentParser()
    parser.add_argument("seed", type=int, help="a random seed")
    args = parser.parse_args()

    # Constants
    DATA_PATH = 'user_movie_rating.npy'
    OUTPUT_PATH = 'result.txt'
    THRESHOLD = 0.5

    # Run LSH Algorithm
    start_time = time.time()
    lsh = NetflixLSH(seed=args.seed)
    lsh.load_and_preprocess_data(DATA_PATH)
    lsh.lsh_search()
    lsh.validate_sim_pairs(THRESHOLD)
    lsh.save_sim_pairs(OUTPUT_PATH)
    print(f"The total runtime is {time.time() - start_time:.2f}s")