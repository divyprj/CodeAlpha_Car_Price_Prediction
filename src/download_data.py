import os
import urllib.request

def download_dataset():
    url = "https://raw.githubusercontent.com/sumit0072/Car-Price-Prediction-Project/master/car%20data.csv"
    
    # Resolve path to data/ folder relative to repository root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "car data.csv")
    
    print(f"Downloading dataset from: {url}")
    try:
        # Use a User-Agent header to avoid issues with basic web requests
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response:
            data = response.read()
            with open(output_path, 'wb') as f:
                f.write(data)
        print(f"Successfully downloaded dataset to: {os.path.abspath(output_path)}")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

if __name__ == "__main__":
    download_dataset()
