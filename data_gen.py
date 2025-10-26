import numpy as np

# Number of labels (classes)
num_labels = 20

# Number of samples per label
samples_per_label = 4

# Feature dimensions
feature_shape = (50, 50, 5)

# Total samples
N = num_labels * samples_per_label

# Generate random feature data (float32 for efficiency)
X = np.random.rand(N, *feature_shape).astype(np.float32)

# Generate labels — each label repeated 4 times
y = np.repeat(np.arange(num_labels), samples_per_label)

import os

os.makedirs("data_loader/AFDB/", exist_ok=True)
np.save("data_loader/AFDB/Features.npy", X)
np.save("data_loader/AFDB/Labels.npy", y)
print("Feature data shape:", X.shape)
print("Labels shape:", y.shape)
print("Unique labels:", len(np.unique(y)))

import numpy as np

# Number of labels (classes)
num_labels = 20

# Number of samples per label
samples_per_label = 2

# Feature dimensions
feature_shape = (50, 50, 5)

# Total samples
N = num_labels * samples_per_label

# Generate random feature data (float32)
X = np.random.rand(N, *feature_shape).astype(np.float32)

# Generate labels — each label repeated twice
y = np.repeat(np.arange(num_labels), samples_per_label)
import os
os.makedirs("data_loader/LFM/", exist_ok=True)
np.save("data_loader/LFM/Features.npy", X)
np.save("data_loader/LFM/Labels.npy", y)
print("Feature data shape:", X.shape)
print("Labels shape:", y.shape)
print("Unique labels:", len(np.unique(y)))
