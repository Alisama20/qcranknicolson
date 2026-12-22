import numpy as np
import pytest

from qcranknicolson import Hamiltonian, Layers

X = np.linspace(0, 10, 101)


def matrix(hamiltonian):
    hopping = hamiltonian.hopping[1:-1]
    return np.diag(hamiltonian.diagonal()) - np.diag(hopping, 1) - np.diag(hopping, -1)


def test_levels_of_a_box_match_the_discrete_formula():
    # With n points and walls one step outside: 2 t (1 - cos(pi j / (n + 1))).
    hamiltonian = Hamiltonian(X, 0.0, mass=0.5, hbar=2.0)
    hopping = 2.0**2 / (2 * 0.5 * 0.1**2)
    expected = 2 * hopping * (1 - np.cos(np.pi * np.arange(1, 102) / 102))
    levels = np.linalg.eigvalsh(matrix(hamiltonian))
    np.testing.assert_allclose(levels, expected, rtol=1e-10)


def test_oscillator_levels_have_an_error_of_second_order():
    def error(points):
        x = np.linspace(-8, 8, points)
        levels = np.linalg.eigvalsh(matrix(Hamiltonian(x, x**2 / 2)))[:4]
        return np.abs(levels - (np.arange(4) + 0.5)).max()

    order = np.log2(error(101) / error(201))
    assert order == pytest.approx(2, abs=0.05)


@pytest.mark.parametrize(
    "potential",
    [
        np.where((X >= 4) & (X < 6), 2.0, 0.0),
        lambda x: np.where((x >= 4) & (x < 6), 2.0, 0.0),
        Layers([3.95, 5.95], [0, 2, 0]),
    ],
    ids=["array", "function", "layers"],
)
def test_the_three_ways_to_give_a_potential_agree(potential):
    values = Hamiltonian(X, potential).potential()
    np.testing.assert_allclose(values, np.where((X > 3.96) & (X < 5.96), 2.0, 0.0), atol=1e-12)


@pytest.mark.parametrize(
    "mass",
    [1 + X, lambda x: 1 + x],
    ids=["array", "function"],
)
def test_the_mass_is_taken_between_the_points(mass):
    hopping = Hamiltonian(X, 0.0, mass=mass).hopping
    middle = (X[1:] + X[:-1]) / 2
    np.testing.assert_allclose(hopping[1:-1], 1 / (2 * (1 + middle) * 0.1**2))
    np.testing.assert_allclose(hopping[[0, -1]], 1 / (2 * (1 + X[[0, -1]]) * 0.1**2))


def test_time_dependent_potential():
    hamiltonian = Hamiltonian(X, lambda x, t: x * t, time_dependent=True)
    np.testing.assert_allclose(hamiltonian.potential(2.0), 2 * X)
    np.testing.assert_allclose(hamiltonian.diagonal(2.0), 2 * X + 100)


def test_layers_average():
    layers = Layers([0, 1, 3], [5, 1, 2, 7])
    np.testing.assert_array_equal(layers([-1, 0, 0.5, 1, 2, 3, 4]), [5, 1, 1, 2, 2, 7, 7])
    left, right = np.array([-2, -1, 0, 0.5, -1, 4]), np.array([-1, 1, 1, 2, 4, 5])
    np.testing.assert_allclose(layers.mean(left, right), [5, 3, 1, 2.5 / 1.5, 17 / 5, 7])
    assert repr(layers) == "Layers([0.0, 1.0, 3.0], [5.0, 1.0, 2.0, 7.0])"


@pytest.mark.parametrize(
    ("edges", "values", "message"),
    [
        ([], [1], "one position or more"),
        ([0, 1], [1, 2], "need 3 values"),
        ([1, 0], [1, 2, 3], "increasing"),
        ([0, np.inf], [1, 2, 3], "finite and increasing"),
        ([0], [1, np.nan], "values must be finite"),
    ],
)
def test_layers_reject_bad_input(edges, values, message):
    with pytest.raises(ValueError, match=message):
        Layers(edges, values)


@pytest.mark.parametrize(
    ("x", "options", "message"),
    [
        ([0, 1], {}, "3 positions or more"),
        ([0, 2, 1], {}, "increasing"),
        ([0, 1, 3], {}, "equally spaced"),
        (X, {"potential": np.zeros(5)}, "the potential has shape"),
        (X, {"potential": np.full(101, np.inf)}, "the potential must be finite"),
        (X, {"mass": np.ones(5)}, "the mass has shape"),
        (X, {"mass": 0.0}, "the mass must be finite and positive"),
        (X, {"hbar": -1.0}, "hbar must be finite and positive"),
    ],
)
def test_bad_input_is_rejected(x, options, message):
    with pytest.raises(ValueError, match=message):
        Hamiltonian(x, **{"potential": 0.0, **options})


def test_a_time_dependent_potential_must_be_a_function():
    with pytest.raises(TypeError, match="function of x and the time"):
        Hamiltonian(X, np.zeros(101), time_dependent=True)
