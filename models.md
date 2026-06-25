from pymongo import MongoClient
from sentence_transformers import SentenceTransformer, util
from geopy.distance import geodesic

bert_model = SentenceTransformer("bert_matching_model")

client = MongoClient("mongodb://localhost:27017/")
db = client["service_platform"]

def get_embedding(text):
    return bert_model.encode(text, convert_to_tensor=True)

def find_matching_providers(seeker_request, seeker_location, max_distance=10):
    seeker_embedding = get_embedding(seeker_request)
    providers = list(db.providers.find({}))

    matched_providers = []
    
    for provider in providers:
        provider_text = " ".join(provider["skills"])
        provider_embedding = get_embedding(provider_text)

        similarity_score = util.pytorch_cos_sim(seeker_embedding, provider_embedding).item()

        if similarity_score > 0.5:  
            provider_location = (provider["location"]["lat"], provider["location"]["lon"])
            dist = geodesic(seeker_location, provider_location).km
            if dist <= max_distance:
                matched_providers.append((provider, similarity_score))

    matched_providers.sort(key=lambda x: x[1], reverse=True)
    
    return [p[0] for p in matched_providers]

seeker_request = "I need arrangements for a Children's Day event"
seeker_location = {"lat": 28.6139, "lon": 77.2090}  
matched = find_matching_providers(seeker_request, seeker_location)

for provider in matched:
    print(provider)
