import numpy as np
import pandas as pd
import pytest

from pgmpy.structure_score import LogLikelihood, LogLikelihoodCondGauss, LogLikelihoodGauss


class TestLogLikelihoodCondGauss:
    def test_score_manual_continuous(self, loglik_cond_gauss_manual_score):
        assert loglik_cond_gauss_manual_score.local_score(variable="A", parents=("B_cat",)) == pytest.approx(
            -1.8378, abs=1e-3
        )
        assert loglik_cond_gauss_manual_score.local_score(variable="A", parents=("B_cat", "B")) == pytest.approx(
            -1.8379, abs=1e-3
        )

    def test_score_manual_categorical(self, loglik_cond_gauss_manual_score):
        assert loglik_cond_gauss_manual_score.local_score(variable="A_cat", parents=("B",)) == pytest.approx(
            2.9024, abs=1e-3
        )
        assert loglik_cond_gauss_manual_score.local_score(variable="A_cat", parents=("B_cat", "A")) == pytest.approx(
            0, abs=1e-3
        )
        assert loglik_cond_gauss_manual_score.local_score(
            variable="A_cat", parents=("B", "B_cat", "C", "C_cat")
        ) == pytest.approx(0, abs=1e-3)

    def test_score_bnlearn_no_parents(self, loglik_cond_gauss_score):
        # score(model2network("[A]"), d[c('A')], type='loglik-g') -> -119.7228
        assert loglik_cond_gauss_score.local_score(variable="A", parents=()) == pytest.approx(-119.7228, abs=1e-3)
        assert loglik_cond_gauss_score.local_score(variable="B", parents=()) == pytest.approx(-257.0067, abs=1e-3)
        assert loglik_cond_gauss_score.local_score(variable="B_cat", parents=()) == pytest.approx(-81.6952, abs=1e-3)
        assert loglik_cond_gauss_score.local_score(variable="C", parents=()) == pytest.approx(-328.2386, abs=1e-3)
        assert loglik_cond_gauss_score.local_score(variable="C_cat", parents=()) == pytest.approx(-130.1208, abs=1e-3)
        assert loglik_cond_gauss_score.local_score(variable="A_cat", parents=()) == pytest.approx(-121.527, abs=1e-3)

    def test_score_bnlearn_continuous_parent(self, loglik_cond_gauss_score):
        # score(model2network("[B][A|B]"), d[c('A', 'B')], type='loglik-g') -> 376.5078
        assert loglik_cond_gauss_score.local_score(variable="A", parents=("B",)) == pytest.approx(-119.4935, abs=1e-3)

    def test_score_bnlearn_categorical_parent(self, loglik_cond_gauss_score):
        # score(model2network("[B_cat][A|B_cat]"), d[c('A', 'B_cat')], type='loglik-cg') -> 200.2201
        assert loglik_cond_gauss_score.local_score(variable="A", parents=("B_cat",)) == pytest.approx(
            -118.5250, abs=1e-3
        )
        # score(model2network("[B_cat][A_cat|B_cat]"), d[c('A_cat', 'B_cat')], type='loglik') -> -199.3171
        assert loglik_cond_gauss_score.local_score(variable="A_cat", parents=("B_cat",)) == pytest.approx(
            -117.6219, abs=1e-3
        )

    def test_score_bnlearn_mixed_parents(self, loglik_cond_gauss_score):
        # score(model2network("[B][B_cat][A|B:B_cat]"), d[c('A', 'B', 'B_cat')], type='loglik-cg') -> 452.0991
        assert loglik_cond_gauss_score.local_score(variable="A", parents=("B_cat", "B")) == pytest.approx(
            -113.2371, abs=1e-3
        )

    def test_score_bnlearn_many_parents(self, loglik_cond_gauss_score):
        # score(model2network("[B][B_cat][C][C_cat][A|B:B_cat:C:C_cat]"), type='loglik-cg') -> -Inf
        assert loglik_cond_gauss_score.local_score(variable="A", parents=("B_cat", "B", "C_cat", "C")) == pytest.approx(
            19.1557, abs=1e-3
        )

    def test_score_bnlearn_continuous_to_categorical(self, loglik_cond_gauss_score):
        # bnlearn doesn't work. Can not have edge from continuous to categorical variable.
        assert loglik_cond_gauss_score.local_score(variable="A_cat", parents=("B",)) == pytest.approx(
            -116.7104, abs=1e-3
        )
        assert loglik_cond_gauss_score.local_score(variable="A_cat", parents=("B_cat", "A")) == pytest.approx(
            -6.1599, abs=1e-3
        )
        assert loglik_cond_gauss_score.local_score(
            variable="A_cat", parents=("B", "B_cat", "C", "C_cat")
        ) == pytest.approx(41.9122, abs=1e-3)

    def test_bool_is_categorical_in_mixed_data(self):
        rng = np.random.default_rng(seed=4)
        data = pd.DataFrame({"A": rng.normal(size=80), "C": rng.normal(size=80), "G": rng.random(80) < 0.5})
        data["A"] += data["G"]
        data["H"] = rng.choice(["x", "y"], size=80)
        as_category = data.assign(G=data["G"].astype("category"))

        for variable, parents in [("A", ("G",)), ("G", ("A",)), ("A", ("C", "G"))]:
            assert LogLikelihoodCondGauss(data).local_score(variable, parents) == pytest.approx(
                LogLikelihoodCondGauss(as_category).local_score(variable, parents), rel=1e-12
            )

    def test_score_invariant_to_parent_scale(self):
        rng = np.random.default_rng(seed=0)
        X = rng.normal(size=(300, 3))
        group = rng.integers(0, 2, size=300)
        y = X.sum(axis=1) + group + rng.normal(size=300)
        families = [
            ("y", ("a", "b", "c")),
            ("y", ("a", "b", "c", "group")),
            ("group", ("a", "b", "c")),
            ("group", ("a", "b", "c", "other")),
            ("y", ("a", "b", "collinear")),
            ("y", ("a", "constant")),
        ]

        scores = []
        for scale in (1, 1e-6, 1e3, 1e6):
            data = pd.DataFrame(X * scale, columns=["a", "b", "c"]).assign(
                y=y,
                collinear=lambda df: 2 * df["a"] - df["b"],
                constant=0.1 * scale,
                group=pd.Categorical(group),
                other=pd.Categorical(np.arange(300) % 3),
            )
            score = LogLikelihoodCondGauss(data)
            scores.append([score.local_score(variable, parents) for variable, parents in families])

            # With only continuous variables, the score is the Gaussian log-likelihood up to the ddof of the covariance.
            assert scores[-1][0] == pytest.approx(
                LogLikelihoodGauss(data[["y", "a", "b", "c"]]).local_score("y", ("a", "b", "c")), abs=1e-2
            )

        for scaled_scores in scores[1:]:
            np.testing.assert_allclose(scaled_scores, scores[0], rtol=1e-6)

    def test_score_missing_target_and_tiny_column(self):
        # Rows with a missing target are ignored, same as in the discrete log-likelihood.
        data = pd.DataFrame(
            {"target": ["a", "a", np.nan, "b", "b", np.nan, "a"], "parent": ["x", "x", "x", "y", "y", "y", "y"]}
        )
        for parents in [(), ("parent",)]:
            assert LogLikelihoodCondGauss(data).local_score("target", parents) == pytest.approx(
                LogLikelihood(data).local_score("target", parents)
            )

        # The standard deviation of `tiny` underflows to 0.
        data = pd.DataFrame({"tiny": [-1e-200, 0.0, 1e-200] * 5, "group": ["u", "v", "w"] * 5})
        data["y"] = np.random.default_rng(seed=0).normal(size=15)
        score = LogLikelihoodCondGauss(data)
        for variable, parents in [("tiny", ()), ("y", ("tiny",)), ("group", ("tiny",))]:
            assert np.isfinite(score.local_score(variable, parents))
