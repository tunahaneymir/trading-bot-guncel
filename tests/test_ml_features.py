"""ML pipeline testleri"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml import DataPreprocessor, FeatureEngineer, ModelManager, MLModelTrainer


@pytest.fixture
def dummy_ohlcv():
    """Dummy OHLCV data"""
    np.random.seed(42)
    return pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='1h'),
        'open': np.random.uniform(100, 110, 100),
        'high': np.random.uniform(105, 115, 100),
        'low': np.random.uniform(95, 105, 100),
        'close': np.random.uniform(100, 110, 100),
        'volume': np.random.uniform(1000, 2000, 100)
    })


class TestDataPreprocessor:
    def test_fit_transform(self, dummy_ohlcv):
        """Fit-transform testi"""
        preprocessor = DataPreprocessor(scaler_type='standard', seed=42)
        result = preprocessor.fit_transform(dummy_ohlcv[['close', 'volume']])

        assert result.shape == (100, 2)
        assert not result.isnull().any().any()

    def test_split_data(self, dummy_ohlcv):
        """Train/val/test split testi"""
        preprocessor = DataPreprocessor(seed=42)
        train, val, test = preprocessor.split_data(dummy_ohlcv)

        assert len(train) + len(val) + len(test) == len(dummy_ohlcv)
        assert len(train) > len(val)
        assert len(val) == len(test)

    def test_save_load(self, dummy_ohlcv, tmp_path):
        """Save-load testi"""
        preprocessor = DataPreprocessor(seed=42)
        preprocessor.fit(dummy_ohlcv[['close']])

        path = tmp_path / "scaler.pkl"
        preprocessor.save(str(path))

        new_preprocessor = DataPreprocessor(seed=42)
        new_preprocessor.load(str(path))

        result1 = preprocessor.transform(dummy_ohlcv[['close']])
        result2 = new_preprocessor.transform(dummy_ohlcv[['close']])

        assert np.allclose(result1, result2)

    def test_handle_missing_values(self, dummy_ohlcv):
        """NaN handling testi"""
        df_with_nan = dummy_ohlcv.copy()
        df_with_nan.loc[5:10, 'close'] = np.nan

        preprocessor = DataPreprocessor(seed=42)
        result = preprocessor.fit_transform(df_with_nan[['close', 'volume']])

        assert not result.isnull().any().any()

    def test_different_scalers(self, dummy_ohlcv):
        """Farklı scaler tipleri testi"""
        for scaler_type in ['standard', 'minmax', 'robust']:
            preprocessor = DataPreprocessor(scaler_type=scaler_type, seed=42)
            result = preprocessor.fit_transform(dummy_ohlcv[['close', 'volume']])

            assert result.shape == (100, 2)
            assert not result.isnull().any().any()


class TestFeatureEngineer:
    def test_generate_features(self, dummy_ohlcv):
        """Feature generation testi"""
        fe = FeatureEngineer(window_sizes=[5, 10], seed=42)
        features = fe.generate_features(dummy_ohlcv)

        assert features.shape[0] == dummy_ohlcv.shape[0]
        assert features.shape[1] > dummy_ohlcv.shape[1]

    def test_price_features(self, dummy_ohlcv):
        """Price features testi"""
        fe = FeatureEngineer(window_sizes=[5], feature_groups=['price'])
        features = fe.generate_features(dummy_ohlcv)

        assert 'returns_5' in features.columns
        assert 'log_returns_5' in features.columns
        assert 'hl_ratio' in features.columns
        assert 'co_ratio' in features.columns

    def test_trend_features(self, dummy_ohlcv):
        """Trend features testi"""
        fe = FeatureEngineer(window_sizes=[5, 10], feature_groups=['trend'])
        features = fe.generate_features(dummy_ohlcv)

        assert 'sma_5' in features.columns
        assert 'ema_5' in features.columns
        assert 'sma_cross_5_10' in features.columns

    def test_volatility_features(self, dummy_ohlcv):
        """Volatility features testi"""
        fe = FeatureEngineer(window_sizes=[5], feature_groups=['volatility'])
        features = fe.generate_features(dummy_ohlcv)

        assert 'volatility_5' in features.columns
        assert 'atr_5' in features.columns
        assert 'bb_width_5' in features.columns

    def test_momentum_features(self, dummy_ohlcv):
        """Momentum features testi"""
        fe = FeatureEngineer(window_sizes=[5, 10], feature_groups=['momentum'])
        features = fe.generate_features(dummy_ohlcv)

        assert 'rsi_5' in features.columns
        assert 'macd_5_10' in features.columns

    def test_select_important_features(self, dummy_ohlcv):
        """Feature selection testi"""
        fe = FeatureEngineer(window_sizes=[5])
        features = fe.generate_features(dummy_ohlcv)

        target = pd.Series(np.random.randint(0, 2, len(features)))

        features_clean = features.dropna()
        target_clean = target[:len(features_clean)]

        selected = fe.select_important_features(
            features_clean,
            target_clean,
            method='correlation',
            top_k=10
        )

        assert len(selected) <= 10
        assert len(selected) > 0

    def test_feature_selection_methods(self, dummy_ohlcv):
        """Farklı feature selection methodları testi"""
        fe = FeatureEngineer(window_sizes=[5])
        features = fe.generate_features(dummy_ohlcv).dropna()

        target = pd.Series(np.random.randint(0, 2, len(features)))

        for method in ['correlation', 'mutual_info', 'tree']:
            selected = fe.select_important_features(
                features,
                target,
                method=method,
                top_k=5
            )

            assert len(selected) <= 5


class TestModelManager:
    def test_save_load_model(self, tmp_path):
        """Model save-load testi"""
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(random_state=42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        model.fit(X, y)

        manager = ModelManager(models_dir=str(tmp_path))
        manager.save_model(model, "test_model")

        loaded_model = manager.load_model("test_model")

        pred1 = model.predict(X[:10])
        pred2 = loaded_model.predict(X[:10])

        assert np.array_equal(pred1, pred2)

    def test_list_models(self, tmp_path):
        """Model listesi testi"""
        from sklearn.linear_model import LogisticRegression

        manager = ModelManager(models_dir=str(tmp_path))

        model = LogisticRegression(random_state=42)
        manager.save_model(model, "model1")
        manager.save_model(model, "model2")

        models = manager.list_models()
        assert len(models) >= 2

    def test_delete_model(self, tmp_path):
        """Model silme testi"""
        from sklearn.linear_model import LogisticRegression

        manager = ModelManager(models_dir=str(tmp_path))

        model = LogisticRegression(random_state=42)
        manager.save_model(model, "test_model")

        models_before = manager.list_models()
        manager.delete_model("test_model")
        models_after = manager.list_models()

        assert len(models_after) < len(models_before)

    def test_checkpoint_creation(self, tmp_path):
        """Checkpoint testi"""
        from sklearn.linear_model import LogisticRegression

        manager = ModelManager(models_dir=str(tmp_path))

        model = LogisticRegression(random_state=42)
        metrics = {'accuracy': 0.85, 'loss': 0.3}

        manager.create_checkpoint(model, epoch=5, metrics=metrics)

        loaded_checkpoint = manager.load_checkpoint(epoch=5)

        assert loaded_checkpoint['epoch'] == 5
        assert loaded_checkpoint['metrics'] == metrics


class TestMLModelTrainer:
    def test_train_dummy(self, dummy_ohlcv):
        """Dummy training testi"""
        dummy_ohlcv['target'] = np.random.randint(0, 2, len(dummy_ohlcv))

        trainer = MLModelTrainer(
            model_type='lightgbm',
            task='classification',
            seed=42
        )

        results = trainer.train(
            df=dummy_ohlcv,
            target_column='target',
            epochs=2
        )

        assert 'best_score' in results
        assert 'train_metrics' in results
        assert results['best_score'] >= 0

    def test_evaluate(self, dummy_ohlcv):
        """Evaluation testi"""
        from sklearn.linear_model import LogisticRegression

        dummy_ohlcv['target'] = np.random.randint(0, 2, len(dummy_ohlcv))

        trainer = MLModelTrainer(
            model_type='lightgbm',
            task='classification',
            seed=42
        )

        model = LogisticRegression(random_state=42)
        X = dummy_ohlcv[['close', 'volume']].fillna(0)
        y = dummy_ohlcv['target']
        model.fit(X, y)

        metrics = trainer.evaluate(model, X, target_series=y)

        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics

    def test_predict(self, dummy_ohlcv):
        """Prediction testi"""
        from sklearn.linear_model import LogisticRegression

        trainer = MLModelTrainer(
            model_type='lightgbm',
            task='classification',
            seed=42
        )

        model = LogisticRegression(random_state=42)
        X = dummy_ohlcv[['close', 'volume']].fillna(0)
        y = np.random.randint(0, 2, len(X))
        model.fit(X, y)

        predictions = trainer.predict(model, X)

        assert len(predictions) == len(X)
        assert predictions.dtype in [np.int32, np.int64]

    def test_get_training_data(self):
        """Training data generation testi"""
        trainer = MLModelTrainer(
            model_type='lightgbm',
            task='classification',
            seed=42
        )

        df = trainer.get_training_data(
            start_date='2020-01-01',
            end_date='2024-01-01',
            symbols=['BTCUSDT', 'ETHUSDT']
        )

        assert len(df) > 0
        assert 'close' in df.columns
        assert 'target' in df.columns
