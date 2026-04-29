import joblib

# Load trained model
model = joblib.load('model.pkl')

# Input from user
team = int(input("Enter Team (number): "))
opponent = int(input("Enter Opponent (number): "))
venue = int(input("Venue (1=Home, 0=Away): "))
form = int(input("Form (1-5): "))

# Prediction
prediction = model.predict([[team, opponent, venue, form]])

if prediction[0] == 1:
    print("Prediction: WIN ✅")
else:
    print("Prediction: LOSS ❌")