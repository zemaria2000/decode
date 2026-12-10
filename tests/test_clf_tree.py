"""
    Testing all features for the classification tree, which include:
        - Tree building process based on classifier
        - Making the predictions for both an entire dataset and one single sample
        - Computing feature importances
        - Plotting the tree
        - Extracting a textual explanation for one single prediction
"""

from decode import ClassificationTree, ClassificationTreeNumba
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.datasets import make_classification
import unittest

class TestClassificationTree(unittest.TestCase):

    def setUp(self):
        self.X, self.y = make_classification(
            n_samples=300, n_features=8, n_informative=4, n_classes=3, random_state=42
        )
        self.model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.model.fit(self.X, self.y)

    def _run_workflow(self, TreeCls):
        tree = TreeCls(
            model=self.model,
            scalerX=None,
            scalerY=None,
            dataset=self.X,
            targets=self.y,
        )
        tree.fit(
            max_depth=4,
            imp_threshold=0.0,
            min_samples_split=2,
            min_impurity_decrease=0.0,
            class_weights='balanced',
            criterium='soft_log_loss',
        )

        # Predictions (batch + single sample)
        preds, paths = tree.predict(self.X, return_paths=True)
        preds_only = tree.predict(self.X)
        np.testing.assert_array_equal(preds, preds_only)
        one_pred, one_path = tree.predict(self.X[0], return_paths=True)
        self.assertEqual(preds[0], one_pred[0])

        # Feature importances
        fi = tree.compute_feature_importance()
        self.assertEqual(len(fi), self.X.shape[1])
        self.assertAlmostEqual(float(np.sum(fi)), 1.0, places=6)

        # Pruning
        pruned = tree.prune_tree(by='depth', threshold=2)
        self.assertTrue(max(pruned.DEPTH) <= 2)

        # Textual explanation
        text = tree.extract_prediction_path(self.X[0])
        self.assertIsInstance(text, str)
        return tree, preds, fi

    def test_clf_tree_features(self):
        self._run_workflow(ClassificationTree)

    def test_clf_tree_numba_equivalence(self):
        for crit in ['gini', 'log_loss', 'soft_gini', 'soft_log_loss', 'brier', 'mutual_info', 'kl', ('gini', 'soft_log_loss')]:
            for adaptive in [False, True]:
                t_base = ClassificationTree(model=self.model, dataset=self.X, targets=self.y, seed=42)
                t_numba = ClassificationTreeNumba(model=self.model, dataset=self.X, targets=self.y, seed=42)

                kw = dict(max_depth=4, n_steps='auto', adaptive=adaptive, criterium=crit, class_weights='balanced')
                t_base.fit(**kw)
                t_numba.fit(**kw)

                self.assertEqual(t_base.FEATURE, t_numba.FEATURE, f"FEATURE mismatch on {crit}, adaptive={adaptive}")
                self.assertEqual(t_base.VALUE, t_numba.VALUE, f"VALUE mismatch on {crit}, adaptive={adaptive}")
                self.assertEqual(t_base.CLASS, t_numba.CLASS, f"CLASS mismatch on {crit}, adaptive={adaptive}")
                np.testing.assert_allclose(t_base.IMPURITY, t_numba.IMPURITY, atol=1e-12)
                np.testing.assert_array_equal(t_base.predict(self.X), t_numba.predict(self.X))
                np.testing.assert_allclose(
                    t_base.compute_feature_importance(),
                    t_numba.compute_feature_importance(),
                    atol=1e-12,
                )

    def test_single_predicted_class_and_n_classes(self):
        # Simulate a model whose hard predictions on dataset contain only class 1 (out of 3 classes)
        single_class_targets = np.ones(len(self.X), dtype=int)
        raw_probs = self.model.predict_proba(self.X).copy()
        # Ensure class 1 is always the argmax while preserving soft probability variation
        raw_probs[:, 1] = np.maximum(raw_probs[:, 0], raw_probs[:, 2]) + 0.25
        raw_probs = raw_probs / raw_probs.sum(axis=1, keepdims=True)

        for TreeCls in (ClassificationTree, ClassificationTreeNumba):
            # 1. Inferred n_classes from target_probs when targets has only 1 unique value
            tree = TreeCls(
                model=self.model,
                dataset=self.X,
                targets=single_class_targets,
                target_probs=raw_probs,
                use_logging=False,
            )
            self.assertEqual(tree.n_classes, 3)
            self.assertEqual(len(tree.target_names), 3)

            tree.fit(
                max_depth=3,
                adaptive=True,
                criterium='soft_log_loss',
                class_weights='balanced',
            )
            self.assertEqual(tree.CLASS[0], 1)
            self.assertEqual(len(tree.CLASS_DIST[0]), 3)
            preds = tree.predict(self.X)
            self.assertTrue(np.all(preds == 1))
            pruned = tree.prune_tree(by='depth', threshold=1)
            self.assertIsInstance(tree.extract_prediction_path(self.X[0]), str)
            self.assertTrue(max(pruned.DEPTH) <= 1)

            # 2. Explicit n_classes with a model lacking predict_proba and predicting only class 2
            class HardOnlyModel:
                def predict(self, X):
                    return np.full(len(X), 2, dtype=int)

            t_hard = TreeCls(
                model=HardOnlyModel(),
                dataset=self.X,
                n_classes=3,
                use_logging=False,
            )
            self.assertEqual(t_hard.n_classes, 3)
            self.assertEqual(t_hard.target_probs.shape, (len(self.X), 3))
            self.assertEqual(len(t_hard.target_names), 3)

    def test_clf_tree_numba_js_acceleration(self):
        for crit in ['js', ('gini', 'js'), ('log_loss', 'js')]:
            for adaptive in [False, True]:
                t_base = ClassificationTree(model=self.model, dataset=self.X, targets=self.y, seed=42, use_logging=False)
                t_numba = ClassificationTreeNumba(model=self.model, dataset=self.X, targets=self.y, seed=42, use_logging=False)

                kw = dict(max_depth=4, n_steps='auto', adaptive=adaptive, criterium=crit, alpha=0.5, class_weights='balanced')
                t_base.fit(**kw)
                t_numba.fit(**kw)

                # Quantized separable 1D histogram JS should closely match exact JS tree
                preds_base = t_base.predict(self.X)
                preds_numba = t_numba.predict(self.X)
                agreement = float(np.mean(preds_base == preds_numba))
                self.assertGreaterEqual(agreement, 0.95, f"Low prediction agreement ({agreement:.3f}) on {crit}, adaptive={adaptive}")
                self.assertAlmostEqual(float(np.sum(t_numba.compute_feature_importance())), 1.0, places=6)


if __name__ == '__main__':
    unittest.main()