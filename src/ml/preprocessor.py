"""Veri önişleme modülü"""

import logging
import pickle
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Veri önişleme pipeline'ı.

    - NaN doldurma (forward fill, interpolation)
    - Outlier clipping (IQR yöntemi)
    - Train/Validation/Test split (stratified mümkünse)
    - Scaling (MinMaxScaler, StandardScaler wrapper)
    """

    def __init__(self, scaler_type: str = "standard", seed: int = 42):
        """
        Args:
            scaler_type: "standard", "minmax", "robust"
            seed: Rastgelelik için seed
        """
        self.scaler_type = scaler_type
        self.seed = seed
        self.scaler = None
        self._is_fitted = False

        np.random.seed(seed)

        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")

        logger.info(f"DataPreprocessor initialized with scaler={scaler_type}, seed={seed}")

    def fit(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """
        Scaler parametrelerini öğren.

        Args:
            df: Eğitim verisi

        Returns:
            self: Fitted preprocessor
        """
        try:
            df_clean = self._handle_missing_values(df.copy())
            df_clean = self._handle_outliers(df_clean)

            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                self.scaler.fit(df_clean[numeric_cols])
                self._is_fitted = True
                logger.info(f"Preprocessor fitted on {len(numeric_cols)} numeric columns")
            else:
                logger.warning("No numeric columns found for fitting")

            return self
        except Exception as e:
            logger.error(f"Error in fit: {e}")
            raise

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Veriyi dönüştür.

        Args:
            df: Dönüştürülecek veri

        Returns:
            pd.DataFrame: Dönüştürülmüş veri
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor not fitted. Call fit() first.")

        try:
            df_clean = self._handle_missing_values(df.copy())
            df_clean = self._handle_outliers(df_clean)

            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                df_clean[numeric_cols] = self.scaler.transform(df_clean[numeric_cols])

            return df_clean
        except Exception as e:
            logger.error(f"Error in transform: {e}")
            raise

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit + transform.

        Args:
            df: Eğitim verisi

        Returns:
            pd.DataFrame: Dönüştürülmüş veri
        """
        self.fit(df)
        return self.transform(df)

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        NaN değerleri doldur (forward fill + interpolation).

        Args:
            df: DataFrame

        Returns:
            pd.DataFrame: Temizlenmiş veri
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(method='ffill')
                df[col] = df[col].interpolate(method='linear', limit_direction='both')

                if df[col].isnull().any():
                    df[col] = df[col].fillna(df[col].median())

        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Outlier'ları IQR yöntemiyle clip et.

        Args:
            df: DataFrame

        Returns:
            pd.DataFrame: Outlier'sız veri
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR

            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

        return df

    def split_data(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Train/Val/Test split (70/15/15).

        Args:
            df: Bölünecek veri
            train_ratio: Train oranı
            val_ratio: Validation oranı

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (train, val, test)
        """
        n = len(df)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)

        train = df.iloc[:train_size].copy()
        val = df.iloc[train_size:train_size + val_size].copy()
        test = df.iloc[train_size + val_size:].copy()

        logger.info(
            f"Data split: train={len(train)}, val={len(val)}, test={len(test)}"
        )

        return train, val, test

    def save(self, path: str = "models/feature_scaler.pkl") -> None:
        """
        Scaler'ı kaydet.

        Args:
            path: Kayıt yolu
        """
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

            with open(path, 'wb') as f:
                pickle.dump({
                    'scaler': self.scaler,
                    'scaler_type': self.scaler_type,
                    'is_fitted': self._is_fitted,
                    'seed': self.seed
                }, f)

            logger.info(f"Preprocessor saved to {path}")
        except Exception as e:
            logger.error(f"Error saving preprocessor: {e}")
            raise

    def load(self, path: str = "models/feature_scaler.pkl") -> None:
        """
        Scaler'ı yükle.

        Args:
            path: Yükleme yolu
        """
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)

            self.scaler = data['scaler']
            self.scaler_type = data['scaler_type']
            self._is_fitted = data['is_fitted']
            self.seed = data.get('seed', 42)

            logger.info(f"Preprocessor loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading preprocessor: {e}")
            raise
