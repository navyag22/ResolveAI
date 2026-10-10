import joblib

saved_data = joblib.load(
    "Models/model1.pkl"
)

print("Object Type:", type(saved_data))

if isinstance(saved_data, dict):

    print("\nDictionary Keys:")

    for key, value in saved_data.items():

        print(
            key,
            "->",
            type(value)
        )