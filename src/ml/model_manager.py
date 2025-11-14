"""Model yönetim modülü"""

import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ModelManager:
    """
    ML model yöneticisi.

    Desteklenen Modeller:
    - LightGBM (direction tahmin)
    - LSTM/GRU (price tahmin)
    - Sklearn modelleri (LogisticRegression, RandomForest vs.)
    """

    def __init__(self, models_dir: str = "models"):
        """
        Args:
            models_dir: Model kayıt dizini
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoints_dir = self.models_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"ModelManager initialized with dir={models_dir}")

    def save_model(
        self,
        model: Any,
        name: str,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Model kaydet.

        Args:
            model: Model objesi
            name: Model adı (örn: "lightgbm_direction_v1")
            metadata: Versiyon, metrics, timestamp vs.

        Saves to:
            models/{name}.pkl (sklearn, lgbm)
            models/{name}.h5 (keras/tensorflow)
            models/{name}.pt (pytorch)
        """
        try:
            model_type = type(model).__name__

            if 'tensorflow' in str(type(model).__module__) or 'keras' in str(type(model).__module__):
                model_path = self.models_dir / f"{name}.h5"
                model.save(str(model_path))
                extension = '.h5'

            elif 'torch' in str(type(model).__module__):
                import torch
                model_path = self.models_dir / f"{name}.pt"
                torch.save(model.state_dict(), str(model_path))
                extension = '.pt'

            else:
                model_path = self.models_dir / f"{name}.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                extension = '.pkl'

            if metadata is None:
                metadata = {}

            metadata.update({
                'name': name,
                'type': model_type,
                'extension': extension,
                'saved_at': datetime.now().isoformat(),
                'path': str(model_path)
            })

            metadata_path = self.models_dir / f"{name}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"Model saved: {model_path}")

        except Exception as e:
            logger.error(f"Error saving model {name}: {e}")
            raise

    def load_model(self, name: str) -> Any:
        """
        Model yükle.

        Args:
            name: Model adı

        Returns:
            Any: Model objesi
        """
        try:
            pkl_path = self.models_dir / f"{name}.pkl"
            h5_path = self.models_dir / f"{name}.h5"
            pt_path = self.models_dir / f"{name}.pt"

            if pkl_path.exists():
                with open(pkl_path, 'rb') as f:
                    model = pickle.load(f)
                logger.info(f"Model loaded from {pkl_path}")
                return model

            elif h5_path.exists():
                try:
                    from tensorflow import keras
                    model = keras.models.load_model(str(h5_path))
                    logger.info(f"Model loaded from {h5_path}")
                    return model
                except ImportError:
                    logger.error("TensorFlow not installed")
                    raise

            elif pt_path.exists():
                try:
                    import torch
                    model = torch.load(str(pt_path))
                    logger.info(f"Model loaded from {pt_path}")
                    return model
                except ImportError:
                    logger.error("PyTorch not installed")
                    raise

            else:
                raise FileNotFoundError(f"Model not found: {name}")

        except Exception as e:
            logger.error(f"Error loading model {name}: {e}")
            raise

    def list_models(self) -> List[Dict[str, Any]]:
        """
        Mevcut modelleri listele (name, size, modified_date).

        Returns:
            List[Dict[str, Any]]: Model listesi
        """
        try:
            models = []

            for ext in ['.pkl', '.h5', '.pt']:
                for model_path in self.models_dir.glob(f"*{ext}"):
                    if model_path.name.endswith('_metadata.json'):
                        continue

                    name = model_path.stem
                    size = model_path.stat().st_size
                    modified = datetime.fromtimestamp(
                        model_path.stat().st_mtime
                    ).isoformat()

                    metadata_path = self.models_dir / f"{name}_metadata.json"
                    metadata = {}
                    if metadata_path.exists():
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)

                    models.append({
                        'name': name,
                        'path': str(model_path),
                        'size_bytes': size,
                        'size_mb': round(size / (1024 * 1024), 2),
                        'modified': modified,
                        'metadata': metadata
                    })

            logger.info(f"Found {len(models)} models")
            return models

        except Exception as e:
            logger.error(f"Error listing models: {e}")
            raise

    def delete_model(self, name: str) -> None:
        """
        Model sil.

        Args:
            name: Model adı
        """
        try:
            deleted = False

            for ext in ['.pkl', '.h5', '.pt']:
                model_path = self.models_dir / f"{name}{ext}"
                if model_path.exists():
                    model_path.unlink()
                    deleted = True

            metadata_path = self.models_dir / f"{name}_metadata.json"
            if metadata_path.exists():
                metadata_path.unlink()

            if deleted:
                logger.info(f"Model deleted: {name}")
            else:
                logger.warning(f"Model not found: {name}")

        except Exception as e:
            logger.error(f"Error deleting model {name}: {e}")
            raise

    def create_checkpoint(
        self,
        model: Any,
        epoch: int,
        metrics: Dict[str, float]
    ) -> None:
        """
        Training checkpoint oluştur.

        Args:
            model: Model objesi
            epoch: Epoch numarası
            metrics: Metrikler

        Saves to: models/checkpoints/epoch_{epoch}.pkl
        """
        try:
            checkpoint_path = self.checkpoints_dir / f"epoch_{epoch}.pkl"

            checkpoint_data = {
                'model': model,
                'epoch': epoch,
                'metrics': metrics,
                'timestamp': datetime.now().isoformat()
            }

            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)

            logger.info(
                f"Checkpoint saved: epoch={epoch}, "
                f"metrics={metrics}"
            )

        except Exception as e:
            logger.error(f"Error creating checkpoint for epoch {epoch}: {e}")
            raise

    def load_checkpoint(self, epoch: int) -> Any:
        """
        Checkpoint yükle.

        Args:
            epoch: Epoch numarası

        Returns:
            Any: Checkpoint data (model, metrics, timestamp)
        """
        try:
            checkpoint_path = self.checkpoints_dir / f"epoch_{epoch}.pkl"

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: epoch {epoch}")

            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)

            logger.info(f"Checkpoint loaded: epoch={epoch}")
            return checkpoint_data

        except Exception as e:
            logger.error(f"Error loading checkpoint for epoch {epoch}: {e}")
            raise

    def cleanup_old_checkpoints(self, keep_last_n: int = 5) -> None:
        """
        Eski checkpoint'leri temizle.

        Args:
            keep_last_n: Son N checkpoint'i tut
        """
        try:
            checkpoints = sorted(
                self.checkpoints_dir.glob("epoch_*.pkl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )

            if len(checkpoints) > keep_last_n:
                for checkpoint in checkpoints[keep_last_n:]:
                    checkpoint.unlink()
                    logger.info(f"Deleted old checkpoint: {checkpoint.name}")

        except Exception as e:
            logger.error(f"Error cleaning up checkpoints: {e}")
            raise
