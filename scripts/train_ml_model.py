"""
ML model eğitim script'i.

Usage:
    python -m scripts.train_ml_model --model lightgbm --epochs 100
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config_manager import ConfigManager
from src.ml import MLModelTrainer, DataPreprocessor, FeatureEngineer


def setup_logging():
    """Logging kurulumu"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        handlers=[
            logging.FileHandler('logs/ml_training.log'),
            logging.StreamHandler()
        ]
    )


def main():
    parser = argparse.ArgumentParser(description='ML Model Training')
    parser.add_argument('--model', type=str, default='lightgbm',
                        choices=['lightgbm', 'xgboost', 'rf'],
                        help='Model type')
    parser.add_argument('--task', type=str, default='classification',
                        choices=['classification', 'regression'],
                        help='Task type')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--config', type=str, default=None,
                        help='Config file path')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    try:
        logger.info("="*60)
        logger.info("ML MODEL TRAINING STARTED")
        logger.info("="*60)
        logger.info(f"Model: {args.model}")
        logger.info(f"Task: {args.task}")
        logger.info(f"Epochs: {args.epochs}")
        logger.info(f"Seed: {args.seed}")

        config_manager = ConfigManager()
        ml_config = config_manager.get('ml', {})

        if args.config:
            logger.info(f"Loading custom config from {args.config}")

        model_config = ml_config.get('models', {}).get(args.model, {})

        logger.info("Initializing ML trainer...")
        trainer = MLModelTrainer(
            model_type=args.model,
            task=args.task,
            config=model_config,
            seed=args.seed
        )

        logger.info("Loading training data...")
        df = trainer.get_training_data(
            start_date='2020-01-01',
            end_date='2024-01-01',
            symbols=['BTCUSDT', 'ETHUSDT']
        )

        logger.info(f"Data loaded: {len(df)} samples")

        logger.info("Starting training...")
        results = trainer.train(
            df=df,
            target_column='target',
            epochs=args.epochs
        )

        logger.info("="*60)
        logger.info("TRAINING RESULTS")
        logger.info("="*60)
        logger.info(f"Best Score: {results['best_score']:.4f}")
        logger.info(f"Training Time: {results['training_time']:.2f}s")

        logger.info("\nTrain Metrics:")
        for key, value in results['train_metrics'].items():
            logger.info(f"  {key}: {value:.4f}")

        logger.info("\nValidation Metrics:")
        for key, value in results['val_metrics'].items():
            logger.info(f"  {key}: {value:.4f}")

        if 'test_metrics' in results:
            logger.info("\nTest Metrics:")
            for key, value in results['test_metrics'].items():
                logger.info(f"  {key}: {value:.4f}")

        logger.info(f"\nModel saved to: {results['model_path']}")

        logger.info("="*60)
        logger.info("ML MODEL TRAINING COMPLETED SUCCESSFULLY")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Error in training: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
