import joblib

def generate_model(model, name):
    joblib.dump(model, f"./models/{name}.pkl")