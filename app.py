from flask import Flask, render_template, request
from surprise import SVD, Dataset
from surprise.model_selection import train_test_split
from collections import defaultdict
import random
import requests
import os

app = Flask(__name__)

# TMDB API configuration
API_KEY = "3472b1257b752bdd91390aa5039a3eb7"
BASE_URL = "https://api.themoviedb.org/3"
IMG_URL = "https://image.tmdb.org/t/p/w500"

# Load MovieLens dataset
data = Dataset.load_builtin('ml-100k')
trainset, testset = train_test_split(data, test_size=0.25)

# Train model
algo = SVD()
algo.fit(trainset)

# Load movie names
movie_names = {}
path = os.path.expanduser("~/.surprise_data/ml-100k/ml-100k/u.item")
with open(path, encoding='ISO-8859-1') as f:
    for line in f:
        parts = line.strip().split('|')
        movie_id, movie_name = parts[0], parts[1]
        movie_names[movie_id] = movie_name

# Get top-N recommendations
def get_top_n(predictions, n=5):
    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, est))
    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = user_ratings[:n]
    return top_n

predictions = algo.test(testset)
top_n = get_top_n(predictions, n=5)

# Function to fetch poster and summary from TMDB
def fetch_movie_details(title):
    try:
        url = f"{BASE_URL}/search/movie?api_key={API_KEY}&query={title}"
        response = requests.get(url)
        data = response.json()
        if data.get("results"):
            movie = data["results"][0]
            poster = IMG_URL + movie["poster_path"] if movie.get("poster_path") else "https://via.placeholder.com/120x180?text=No+Poster"
            summary = movie["overview"] if movie.get("overview") else "No summary available."
            return {"poster": poster, "summary": summary}
    except Exception as e:
        print("TMDB fetch failed:", e)
    return {"poster": "https://via.placeholder.com/120x180?text=No+Poster", "summary": "No summary available."}

# Flask routes
@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    if request.method == "POST":
        user_id = request.form.get("user_id")
        if user_id in top_n:
            for iid, rating in top_n[user_id]:
                title = movie_names[iid]
                details = fetch_movie_details(title)
                recommendations.append({
                    "title": title,
                    "rating": round(rating, 1),
                    "poster": details["poster"],
                    "summary": details["summary"]
                })
        else:
            # Random sample if user_id not found
            sample_titles = random.sample(list(movie_names.values()), 5)
            for title in sample_titles:
                details = fetch_movie_details(title)
                recommendations.append({
                    "title": title,
                    "rating": round(random.uniform(6, 9), 1),
                    "poster": details["poster"],
                    "summary": details["summary"]
                })
    return render_template("index.html", recommendations=recommendations)

if __name__ == "__main__":
    app.run(debug=True)
