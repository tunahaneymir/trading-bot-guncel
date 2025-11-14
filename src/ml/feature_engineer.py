"""Feature engineering modülü"""

import logging
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    ML feature'ları üreten sınıf.

    Feature Kategorileri:
    - Price-based: Returns, log returns, price ratios
    - Trend: SMA, EMA crossovers, trend strength
    - Volatility: ATR, Bollinger Bands, volatility ratio
    - Momentum: RSI, MACD, Stochastic
    - Volume: Volume ratios, OBV, VWAP
    - Risk: RR weights, drawdown, risk scores (entegrasyon hook'u)
    """

    def __init__(
        self,
        window_sizes: List[int] = [5, 10, 20],
        feature_groups: List[str] = ["price", "trend", "volatility", "momentum"]
    ):
        """
        Args:
            window_sizes: Rolling window boyutları
            feature_groups: Hangi feature grupları üretilecek
        """
        self.window_sizes = window_sizes
        self.feature_groups = feature_groups
        logger.info(
            f"FeatureEngineer initialized with windows={window_sizes}, "
            f"groups={feature_groups}"
        )

    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tüm feature'ları üret.

        Args:
            df: OHLCV verisi

        Returns:
            pd.DataFrame: Feature'lı veri
        """
        try:
            result = df.copy()

            if "price" in self.feature_groups:
                result = self.generate_price_features(result)

            if "trend" in self.feature_groups:
                result = self.generate_trend_features(result)

            if "volatility" in self.feature_groups:
                result = self.generate_volatility_features(result)

            if "momentum" in self.feature_groups:
                result = self.generate_momentum_features(result)

            if "volume" in self.feature_groups:
                result = self.generate_volume_features(result)

            logger.info(
                f"Generated {result.shape[1] - df.shape[1]} new features"
            )

            return result
        except Exception as e:
            logger.error(f"Error generating features: {e}")
            raise

    def generate_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Price-based feature'lar.

        Args:
            df: OHLCV verisi

        Returns:
            pd.DataFrame: Price feature'lı veri
        """
        result = df.copy()

        if 'close' in result.columns:
            for window in self.window_sizes:
                result[f'returns_{window}'] = result['close'].pct_change(window)
                result[f'log_returns_{window}'] = np.log(
                    result['close'] / result['close'].shift(window)
                )

        if 'high' in result.columns and 'low' in result.columns:
            result['hl_ratio'] = result['high'] / result['low']

        if 'close' in result.columns and 'open' in result.columns:
            result['co_ratio'] = result['close'] / result['open']

        return result

    def generate_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trend feature'ları.

        Args:
            df: OHLCV verisi

        Returns:
            pd.DataFrame: Trend feature'lı veri
        """
        result = df.copy()

        if 'close' not in result.columns:
            return result

        for window in self.window_sizes:
            result[f'sma_{window}'] = result['close'].rolling(window).mean()
            result[f'ema_{window}'] = result['close'].ewm(
                span=window, adjust=False
            ).mean()

        if len(self.window_sizes) >= 2:
            fast = self.window_sizes[0]
            slow = self.window_sizes[1]

            result[f'sma_cross_{fast}_{slow}'] = (
                result[f'sma_{fast}'] - result[f'sma_{slow}']
            )
            result[f'ema_cross_{fast}_{slow}'] = (
                result[f'ema_{fast}'] - result[f'ema_{slow}']
            )

        return result

    def generate_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Volatilite feature'ları.

        Args:
            df: OHLCV verisi

        Returns:
            pd.DataFrame: Volatility feature'lı veri
        """
        result = df.copy()

        if 'close' in result.columns:
            for window in self.window_sizes:
                result[f'volatility_{window}'] = (
                    result['close'].pct_change().rolling(window).std()
                )

        if 'high' in result.columns and 'low' in result.columns and 'close' in result.columns:
            for window in self.window_sizes:
                tr1 = result['high'] - result['low']
                tr2 = abs(result['high'] - result['close'].shift(1))
                tr3 = abs(result['low'] - result['close'].shift(1))

                tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                result[f'atr_{window}'] = tr.rolling(window).mean()

        if 'close' in result.columns:
            for window in self.window_sizes:
                sma = result['close'].rolling(window).mean()
                std = result['close'].rolling(window).std()

                result[f'bb_upper_{window}'] = sma + 2 * std
                result[f'bb_lower_{window}'] = sma - 2 * std
                result[f'bb_width_{window}'] = (
                    (result[f'bb_upper_{window}'] - result[f'bb_lower_{window}'])
                    / sma
                )

        return result

    def generate_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Momentum feature'ları.

        Args:
            df: OHLCV verisi

        Returns:
            pd.DataFrame: Momentum feature'lı veri
        """
        result = df.copy()

        if 'close' not in result.columns:
            return result

        for window in self.window_sizes:
            delta = result['close'].diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)

            avg_gain = gain.rolling(window).mean()
            avg_loss = loss.rolling(window).mean()

            rs = avg_gain / (avg_loss + 1e-10)
            result[f'rsi_{window}'] = 100 - (100 / (1 + rs))

        if len(self.window_sizes) >= 2:
            fast = self.window_sizes[0]
            slow = self.window_sizes[1]
            signal = 9

            ema_fast = result['close'].ewm(span=fast, adjust=False).mean()
            ema_slow = result['close'].ewm(span=slow, adjust=False).mean()

            result[f'macd_{fast}_{slow}'] = ema_fast - ema_slow
            result[f'macd_signal_{fast}_{slow}'] = (
                result[f'macd_{fast}_{slow}'].ewm(span=signal, adjust=False).mean()
            )
            result[f'macd_hist_{fast}_{slow}'] = (
                result[f'macd_{fast}_{slow}'] - result[f'macd_signal_{fast}_{slow}']
            )

        return result

    def generate_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Volume feature'ları.

        Args:
            df: OHLCV verisi

        Returns:
            pd.DataFrame: Volume feature'lı veri
        """
        result = df.copy()

        if 'volume' not in result.columns:
            return result

        for window in self.window_sizes:
            result[f'volume_sma_{window}'] = result['volume'].rolling(window).mean()
            result[f'volume_ratio_{window}'] = (
                result['volume'] / (result[f'volume_sma_{window}'] + 1e-10)
            )

        if 'close' in result.columns and 'volume' in result.columns:
            result['obv'] = (
                np.sign(result['close'].diff()) * result['volume']
            ).fillna(0).cumsum()

            if 'high' in result.columns and 'low' in result.columns:
                typical_price = (
                    result['high'] + result['low'] + result['close']
                ) / 3

                for window in self.window_sizes:
                    result[f'vwap_{window}'] = (
                        (typical_price * result['volume']).rolling(window).sum()
                        / (result['volume'].rolling(window).sum() + 1e-10)
                    )

        return result

    def generate_risk_features(
        self,
        df: pd.DataFrame,
        rr_weights: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Risk feature'ları (gelecekte RR sistem entegrasyonu için hook).

        Args:
            df: OHLCV verisi
            rr_weights: AdaptiveRRSystem'den gelen ağırlıklar

        Returns:
            pd.DataFrame: Risk feature'lı veri
        """
        result = df.copy()

        if 'close' in result.columns:
            for window in self.window_sizes:
                returns = result['close'].pct_change()
                cumulative_returns = (1 + returns).cumprod()
                running_max = cumulative_returns.rolling(window, min_periods=1).max()

                result[f'drawdown_{window}'] = (
                    (cumulative_returns - running_max) / running_max
                )

        if rr_weights is not None:
            result['rr_weight'] = rr_weights.get('rl_factor', 1.0)
            result['rr_learning_rate'] = rr_weights.get('learning_rate', 0.02)

        return result

    def select_important_features(
        self,
        df: pd.DataFrame,
        target: pd.Series,
        method: str = "correlation",
        top_k: int = 50
    ) -> List[str]:
        """
        Feature selection (correlation, mutual_info, tree_importance).

        Args:
            df: Feature DataFrame
            target: Hedef değişken
            method: "correlation", "mutual_info", "tree"
            top_k: En önemli K feature

        Returns:
            List[str]: Seçilen feature isimleri
        """
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_cols) == 0:
                logger.warning("No numeric columns for feature selection")
                return []

            df_clean = df[numeric_cols].fillna(0)
            target_clean = target.fillna(0)

            min_len = min(len(df_clean), len(target_clean))
            df_clean = df_clean.iloc[:min_len]
            target_clean = target_clean.iloc[:min_len]

            if method == "correlation":
                correlations = df_clean.corrwith(target_clean).abs()
                selected = correlations.nlargest(min(top_k, len(correlations))).index.tolist()

            elif method == "mutual_info":
                mi_scores = mutual_info_classif(
                    df_clean,
                    target_clean,
                    random_state=42
                )
                mi_df = pd.DataFrame({
                    'feature': numeric_cols,
                    'score': mi_scores
                }).sort_values('score', ascending=False)

                selected = mi_df.head(min(top_k, len(mi_df)))['feature'].tolist()

            else:
                from sklearn.ensemble import RandomForestClassifier

                rf = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
                rf.fit(df_clean, target_clean)

                importance_df = pd.DataFrame({
                    'feature': numeric_cols,
                    'importance': rf.feature_importances_
                }).sort_values('importance', ascending=False)

                selected = importance_df.head(min(top_k, len(importance_df)))['feature'].tolist()

            logger.info(f"Selected {len(selected)} features using {method}")
            return selected

        except Exception as e:
            logger.error(f"Error in feature selection: {e}")
            raise
