import os
import urllib.request

# If a file named 'test_images' exists by mistake, remove it
if os.path.exists("test_images") and not os.path.isdir("test_images"):
    os.remove("test_images")

# Safely create the directory
os.makedirs("test_images", exist_ok=True)

# Reliable public domain grocery shelf image URL
image_url = "https://upload.wikimedia.org/wikipedia/commons/5/5a/Supermarket_shelves.jpg"
output_path = "test_images/shelf_test.jpg"

print("Downloading sample grocery shelf image...")
urllib.request.urlretrieve(image_url, output_path)
print(f"Success! Image saved to {output_path}")