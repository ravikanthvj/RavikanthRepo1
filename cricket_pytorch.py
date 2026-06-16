import torch


TRAINING_EXAMPLES = [
    # runs, overs, wickets, final_score
    [55, 10.0, 1, 285],
    [75, 15.0, 2, 275],
    [100, 20.0, 2, 290],
    [120, 25.0, 3, 270],
    [150, 30.0, 3, 295],
    [170, 35.0, 4, 285],
    [200, 40.0, 4, 305],
    [210, 40.0, 6, 275],
    [230, 45.0, 5, 285],
    [250, 47.0, 6, 275],
]


def overs_to_balls(overs):
    completed_overs = int(overs)
    balls = round((overs - completed_overs) * 10)
    return completed_overs * 6 + balls


def make_features(runs, overs, wickets, match_overs=50):
    balls_played = overs_to_balls(overs)
    total_balls = match_overs * 6
    run_rate = runs / (balls_played / 6)

    return [
        runs / 350,
        balls_played / total_balls,
        wickets / 10,
        run_rate / 10,
    ]


def build_training_data():
    x_values = []
    y_values = []

    for runs, overs, wickets, final_score in TRAINING_EXAMPLES:
        x_values.append(make_features(runs, overs, wickets))
        y_values.append([final_score / 350])

    return torch.tensor(x_values, dtype=torch.float32), torch.tensor(y_values, dtype=torch.float32)


def train_model():
    torch.manual_seed(7)

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 12),
        torch.nn.ReLU(),
        torch.nn.Linear(12, 1),
    )

    x_train, y_train = build_training_data()
    loss_function = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    for epoch in range(6000):
        predicted_score = model(x_train)
        loss = loss_function(predicted_score, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 1500 == 0:
            print(f"Epoch {epoch:4d} | Loss: {loss.item():.6f}")

    return model


def predict_final_score(model, runs, overs, wickets):
    features = torch.tensor([make_features(runs, overs, wickets)], dtype=torch.float32)

    with torch.no_grad():
        prediction = model(features).item() * 350

    return round(max(runs, prediction))


def main():
    model = train_model()

    india_prediction = predict_final_score(model, runs=214, overs=40.3, wickets=5)
    australia_prediction = predict_final_score(model, runs=199, overs=38.1, wickets=5)

    print("\nCRICKET SCORE PREDICTION")
    print("-" * 40)
    print(f"India predicted final score     : {india_prediction}")
    print(f"Australia predicted final score : {australia_prediction}")


if __name__ == "__main__":
    main()
