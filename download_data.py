import kagglehub

# Download latest version
path = kagglehub.dataset_download("brsdincer/star-type-classification")

print("Path to dataset files:", path)
