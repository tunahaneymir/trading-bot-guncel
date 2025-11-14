"""ML model eğitim modülü"""

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, mean_squared_error, r2_score
)

from .preprocessor import DataPreprocessor
from .feature_engineer import FeatureEngineer
from .model_manager import ModelManager

logger = logging.getLogger(__name__)


class MLModelTrainer:
    """
    ML model eğitim pipeline'ı.

    Bileşenler:
    - DataPreprocessor
    - FeatureEngineer
    - ModelManager
    """

    def __init__(
        self,
        model_type: str = "lightgbm",
        task: str = "classification",
        config: Optional[Dict] = None,
        seed: int = 42
    ):
        """
        Args:
            model_type: "lightgbm", "xgboost", "lstm", "rf"
            task: "classification" (direction), "regression" (price)
            config: Model hyperparameters
            seed: Rastgelelik seed
        """
        self.model_type = model_type
        self.task = task
        self.config = config or {}
        self.seed = seed

        self.preprocessor = DataPreprocessor(seed=seed)
        self.feature_engineer = FeatureEngineer()
        self.model_manager = ModelManager()

        self.model = None

        np.random.seed(seed)

        logger.info(
            f"MLModelTrainer initialized: type={model_type}, "
            f"task={task}, seed={seed}"
        )

    def train(
        self,
        df: pd.DataFrame,
        target_column: str = "target",
        epochs: int = 100,
        early_stopping_rounds: int = 10
    ) -> Dict[str, Any]:
        """
        Model eğitimi.

        Args:
            df: Eğitim verisi
            target_column: Hedef değişken
            epochs: Maksimum epoch sayısı
            early_stopping_rounds: Erken durma

        Returns:
            {
                'best_score': float,
                'train_metrics': {...},
                'val_metrics': {...},
                'model_path': str,
                'training_time': float
            }
        """
        try:
            start_time = time.time()

            logger.info("Starting training pipeline...")

            if target_column not in df.columns:
                raise ValueError(f"Target column '{target_column}' not found")

            y = df[target_column].copy()
            X = df.drop(columns=[target_column])

            logger.info("Generating features...")
            X = self.feature_engineer.generate_features(X)

            logger.info("Preprocessing data...")
            train_X, val_X, test_X = self.preprocessor.split_data(X)
            train_y = y.iloc[:len(train_X)]
            val_y = y.iloc[len(train_X):len(train_X) + len(val_X)]
            test_y = y.iloc[len(train_X) + len(val_X):]

            train_X = self.preprocessor.fit_transform(train_X)
            val_X = self.preprocessor.transform(val_X)
            test_X = self.preprocessor.transform(test_X)

            train_X = train_X.fillna(0)
            val_X = val_X.fillna(0)
            test_X = test_X.fillna(0)

            logger.info(
                f"Data shapes: train={train_X.shape}, "
                f"val={val_X.shape}, test={test_X.shape}"
            )

            logger.info("Training model...")
            self.model = self._create_model()

            if self.model_type in ["lightgbm", "xgboost"]:
                self._train_tree_model(
                    train_X, train_y, val_X, val_y,
                    epochs, early_stopping_rounds
                )
            elif self.model_type == "rf":
                self._train_rf_model(train_X, train_y)
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")

            logger.info("Evaluating model...")
            train_metrics = self.evaluate(self.model, train_X, target_series=train_y)
            val_metrics = self.evaluate(self.model, val_X, target_series=val_y)
            test_metrics = self.evaluate(self.model, test_X, target_series=test_y)

            model_name = f"{self.model_type}_{self.task}_v1"
            self.model_manager.save_model(
                self.model,
                model_name,
                metadata={
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'test_metrics': test_metrics,
                    'config': self.config
                }
            )

            training_time = time.time() - start_time

            results = {
                'best_score': val_metrics.get('accuracy' if self.task == 'classification' else 'r2', 0.0),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
                'model_path': f"models/{model_name}.pkl",
                'training_time': training_time
            }

            logger.info(
                f"Training completed in {training_time:.2f}s. "
                f"Best score: {results['best_score']:.4f}"
            )

            return results

        except Exception as e:
            logger.error(f"Error in training: {e}")
            raise

    def _create_model(self) -> Any:
        """
        Model oluştur.

        Returns:
            Any: Model objesi
        """
        if self.model_type == "lightgbm":
            import lightgbm as lgb

            params = {
                'objective': 'binary' if self.task == 'classification' else 'regression',
                'metric': 'binary_logloss' if self.task == 'classification' else 'rmse',
                'n_estimators': self.config.get('n_estimators', 100),
                'learning_rate': self.config.get('learning_rate', 0.1),
                'max_depth': self.config.get('max_depth', -1),
                'random_state': self.seed,
                'verbose': -1
            }

            if self.task == 'classification':
                return lgb.LGBMClassifier(**params)
            else:
                return lgb.LGBMRegressor(**params)

        elif self.model_type == "xgboost":
            import xgboost as xgb

            params = {
                'objective': 'binary:logistic' if self.task == 'classification' else 'reg:squarederror',
                'n_estimators': self.config.get('n_estimators', 100),
                'learning_rate': self.config.get('learning_rate', 0.1),
                'max_depth': self.config.get('max_depth', 6),
                'random_state': self.seed
            }

            if self.task == 'classification':
                return xgb.XGBClassifier(**params)
            else:
                return xgb.XGBRegressor(**params)

        elif self.model_type == "rf":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            params = {
                'n_estimators': self.config.get('n_estimators', 100),
                'max_depth': self.config.get('max_depth', 10),
                'random_state': self.seed
            }

            if self.task == 'classification':
                return RandomForestClassifier(**params)
            else:
                return RandomForestRegressor(**params)

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _train_tree_model(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        val_X: pd.DataFrame,
        val_y: pd.Series,
        epochs: int,
        early_stopping_rounds: int
    ) -> None:
        """
        Tree-based model eğitimi.
        """
        self.model.fit(
            train_X, train_y,
            eval_set=[(val_X, val_y)],
            eval_metric='logloss' if self.task == 'classification' else 'rmse',
            callbacks=[
                self.model.__class__.__module__.split('.')[0] + '.early_stopping'
                if hasattr(self.model, 'fit') else None
            ]
        )

    def _train_rf_model(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series
    ) -> None:
        """
        Random Forest eğitimi.
        """
        self.model.fit(train_X, train_y)

    def evaluate(
        self,
        model: Any,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        target_series: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Model değerlendirme.

        Args:
            model: Model objesi
            df: Test verisi veya feature DataFrame
            target_column: Hedef değişken kolonu (df içinden alınacaksa)
            target_series: Hedef değişken serisi (direkt verilirse)

        Returns:
            {
                'accuracy': 0.XX,
                'precision': 0.XX,
                'recall': 0.XX,
                'f1': 0.XX,
                'auc': 0.XX
            } (classification için)

            {
                'mse': 0.XX,
                'rmse': 0.XX,
                'r2': 0.XX
            } (regression için)
        """
        try:
            if target_series is not None:
                y_true = target_series
                X = df
            elif target_column is not None:
                y_true = df[target_column]
                X = df.drop(columns=[target_column])
            else:
                raise ValueError("Either target_column or target_series must be provided")

            X = X.fillna(0)
            y_pred = self.predict(model, X)

            if self.task == 'classification':
                y_pred_binary = (y_pred > 0.5).astype(int) if y_pred.dtype == float else y_pred

                metrics = {
                    'accuracy': accuracy_score(y_true, y_pred_binary),
                    'precision': precision_score(y_true, y_pred_binary, zero_division=0),
                    'recall': recall_score(y_true, y_pred_binary, zero_division=0),
                    'f1': f1_score(y_true, y_pred_binary, zero_division=0)
                }

                try:
                    if hasattr(model, 'predict_proba'):
                        y_proba = model.predict_proba(X)[:, 1]
                        metrics['auc'] = roc_auc_score(y_true, y_proba)
                    else:
                        metrics['auc'] = 0.0
                except Exception:
                    metrics['auc'] = 0.0

            else:
                mse = mean_squared_error(y_true, y_pred)
                metrics = {
                    'mse': mse,
                    'rmse': np.sqrt(mse),
                    'r2': r2_score(y_true, y_pred)
                }

            return metrics

        except Exception as e:
            logger.error(f"Error in evaluation: {e}")
            raise

    def predict(
        self,
        model: Any,
        df: pd.DataFrame
    ) -> np.ndarray:
        """
        Tahmin yap.

        Args:
            model: Model objesi
            df: Feature DataFrame

        Returns:
            np.ndarray: Tahminler
        """
        try:
            df_clean = df.fillna(0)
            predictions = model.predict(df_clean)
            return predictions

        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            raise

    def get_training_data(
        self,
        start_date: str,
        end_date: str,
        symbols: List[str]
    ) -> pd.DataFrame:
        """
        Gelecekte PostgresManager entegrasyonu için interface.

        Şu an: Dummy implementation (random data)
        Gelecek: postgres_manager.fetch_ohlcv(start, end, symbols)

        Args:
            start_date: Başlangıç tarihi
            end_date: Bitiş tarihi
            symbols: Sembol listesi

        Returns:
            pd.DataFrame: OHLCV + target verisi
        """
        logger.warning(
            "get_training_data: Using dummy data. "
            "Implement PostgresManager integration for production."
        )

        n_samples = 1000
        df = pd.DataFrame({
            'timestamp': pd.date_range(start_date, periods=n_samples, freq='1h'),
            'symbol': np.random.choice(symbols, n_samples),
            'open': np.random.uniform(100, 110, n_samples),
            'high': np.random.uniform(105, 115, n_samples),
            'low': np.random.uniform(95, 105, n_samples),
            'close': np.random.uniform(100, 110, n_samples),
            'volume': np.random.uniform(1000, 2000, n_samples),
            'target': np.random.randint(0, 2, n_samples)
        })

        return df
