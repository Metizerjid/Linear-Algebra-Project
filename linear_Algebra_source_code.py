import numpy as np
import matplotlib.pyplot as plt

# Define the 3 sample 8x8 grayscale face matrices
face1 = np.array([
    [0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 2, 2, 2, 2, 1, 0],
    [1, 2, 5, 4, 4, 5, 2, 1],
    [1, 2, 4, 0, 0, 4, 2, 1],
    [1, 2, 4, 0, 0, 4, 2, 1],
    [1, 2, 5, 4, 4, 5, 2, 1],
    [0, 1, 2, 2, 2, 2, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0]
])

face2 = np.array([
    [0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 2, 3, 3, 2, 1, 0],
    [1, 2, 5, 5, 5, 5, 2, 1],
    [1, 2, 4, 1, 1, 4, 2, 1],
    [1, 2, 4, 1, 1, 4, 2, 1],
    [1, 2, 5, 5, 5, 5, 2, 1],
    [0, 1, 2, 3, 3, 2, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0]
])

face3 = np.array([
    [0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 3, 3, 3, 3, 1, 0],
    [1, 3, 5, 5, 5, 5, 3, 1],
    [1, 3, 5, 0, 0, 5, 3, 1],
    [1, 3, 5, 0, 0, 5, 3, 1],
    [1, 3, 5, 5, 5, 5, 3, 1],
    [0, 1, 3, 3, 3, 3, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0]
])

# --- Step 1: Convert each image into a vector ---
# Flatten the 8x8 matrices into 1D vectors of size 64
v1 = face1.flatten()
v2 = face2.flatten()
v3 = face3.flatten()

# Combine them into a dataset matrix X (3 faces x 64 features)
X = np.vstack([v1, v2, v3])
n_samples, n_features = X.shape

# --- Step 2: Compute the average face ---
# Calculate the mean across the columns (features)
mu = np.mean(X, axis=0)

# --- Step 3: Center the dataset ---
# Subtract the average face from every face vector
X_centered = X - mu

# --- Step 4: Compute PCA ---
# We use Singular Value Decomposition (SVD) on the centered data.
# The rows of Vt will be our principal directions (eigenfaces).
U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

# The eigenfaces (u_i) are the principal components
eigenfaces = Vt 

# Calculate explained variance to understand feature importance
explained_variance = (S ** 2) / (n_samples - 1)
total_variance = np.sum(explained_variance)
explained_variance_ratio = explained_variance / total_variance

# --- Step 5: Display the first few eigenfaces ---
# Note: Since we have 3 samples, we only have 3 principal components (and the 3rd is essentially 0)
fig, axes = plt.subplots(1, 3, figsize=(10, 4))
fig.suptitle('Step 5: First Few Eigenfaces')
for i in range(3):
    # Reshape the 64-length vector back to 8x8 for visualization
    eigenface_img = eigenfaces[i].reshape(8, 8)
    axes[i].imshow(eigenface_img, cmap='gray')
    axes[i].set_title(f'Eigenface {i+1}')
    axes[i].axis('off')
plt.show()

# --- Step 6: Reconstruct one face using one, two and three principal components ---
# We will reconstruct Face 1 (which is at index 0 in our centered data)
target_face_centered = X_centered[0]
reconstructions = []

# Formula from image_dc43a1.png: x ≈ μ + Σ (a_i * u_i)
for k in [1, 2, 3]:
    # Initialize reconstruction with the average face (μ)
    reconstruction = mu.copy()
    
    # Add the sum of the components up to k
    for i in range(k):
        u_i = eigenfaces[i]
        # Calculate coefficient a_i by projecting the centered face onto the eigenface
        a_i = np.dot(target_face_centered, u_i)
        # Add the weighted eigenface
        reconstruction += a_i * u_i
        
    reconstructions.append(reconstruction)

# --- Step 7: Compare reconstruction quality ---
print("--- Step 7: Reconstruction Quality (Mean Squared Error) ---")
for idx, k in enumerate([1, 2, 3]):
    mse = np.mean((v1 - reconstructions[idx])**2)
    print(f"MSE using {k} principal component(s): {mse:.4f}")
    
# Visualize reconstructions
fig, axes = plt.subplots(1, 4, figsize=(12, 4))
fig.suptitle('Step 6 & 7: Original vs. Reconstructions')
axes[0].imshow(face1, cmap='gray')
axes[0].set_title('Original Face 1')
axes[0].axis('off')

for idx, k in enumerate([1, 2, 3]):
    axes[idx+1].imshow(reconstructions[idx].reshape(8, 8), cmap='gray')
    axes[idx+1].set_title(f'Reconstruction (k={k})')
    axes[idx+1].axis('off')
plt.show()

# --- Step 8: Try classifying a new face using nearest-neighbor distance in PCA coordinates ---
# Let's create a slightly noisy version of Face 2 as our "new face"
new_face = face2.copy()
new_face[0, 0] = 1 # add a little noise
new_face_vector = new_face.flatten()

# Center the new face
new_face_centered = new_face_vector - mu

# Project all training faces into PCA space (find their a_i coefficients for k=2)
# X_pca will be of shape (3, 2)
k_components = 2
X_pca = np.dot(X_centered, eigenfaces[:k_components].T)

# Project the new face into the same PCA space
new_face_pca = np.dot(new_face_centered, eigenfaces[:k_components].T)

# Find Euclidean distance between the new face and all training faces in PCA space
distances = np.linalg.norm(X_pca - new_face_pca, axis=1)
nearest_neighbor_idx = np.argmin(distances)

print("\n--- Step 8: Classification ---")
print(f"Distances to training faces in PCA space: {distances}")
print(f"The new face is classified as Face {nearest_neighbor_idx + 1}")

# --- Step 9: Show the first feature captured and accuracy lost ---
print("\n--- Step 9: Feature Captured and Accuracy Lost ---")
print(f"Variance explained by the FIRST feature (PC1): {explained_variance_ratio[0]*100:.2f}%")
print(f"Variance explained by the SECOND feature (PC2): {explained_variance_ratio[1]*100:.2f}%")

# Accuracy lost if we only use the first feature (100% - variance of 1st feature)
accuracy_lost_pc1 = 100.0 - (explained_variance_ratio[0] * 100)
print(f"Information (accuracy) LOST if only using the first feature: {accuracy_lost_pc1:.2f}%")