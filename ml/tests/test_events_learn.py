"""The learned pass and kicker models' maths on made-up data (saha_ml/events/learn.py)."""

import numpy as np

from saha_ml.events.learn import Scaler, fit_choice, fit_logistic, pick, predict_logistic


def test_logistic_learns_a_clear_rule() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] - 0.5 * x[:, 1] > 0).astype(float)
    model = fit_logistic(x, y, l2=1.0)
    p = predict_logistic(model, x)
    assert ((p >= 0.5) == (y == 1)).mean() > 0.9
    assert model[1][1] > 0 > model[1][2]  # bias first, then the features in order


def test_unknown_features_count_as_average() -> None:
    sc = Scaler.fit(np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]]))
    z = sc(np.array([[np.nan, 4.0]]))
    assert z[0, 0] == 0.0 and abs(z[0, 1]) < 1e-9


def test_choice_picks_the_one_moving_away() -> None:
    rng = np.random.default_rng(1)
    groups, picks = [], []
    for _ in range(60):
        g = rng.normal(size=(4, 2))  # [distance, moving away after]
        j = int(rng.integers(4))
        g[j, 1] += 2.0  # the kicker: the ball leaves them
        groups.append(g)
        picks.append(j)
    model = fit_choice(groups, picks, l2=1.0)
    assert model[1][1] > 1.0 > abs(model[1][0])  # moving away matters, distance here doesn't
    assert sum(pick(model, g) == j for g, j in zip(groups, picks, strict=True)) >= 40  # of 60


def test_names_drawn_without_turkish_marks() -> None:
    from saha_ml.render.events import ascii_text

    assert ascii_text("Çay şeker ılık İzmir ağaç") == "Cay seker ilik Izmir agac"
