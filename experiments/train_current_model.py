import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train existing repository models with explicit experiment arguments.")
    parser.add_argument("--model-name", default="unet_att")
    parser.add_argument("--exp-name", default="D1_current_150ep_cl1")
    parser.add_argument("--train-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train")
    parser.add_argument("--val-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--loss-stage", default="full", choices=["base", "adv", "full"])
    parser.add_argument("--checkpoint-root", default="J:/00_Science/02_Lifespan/01_Code/Centerline/"
                                                     "CenterlineSegmentation/experiments/runs/")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--load-model", default=None, help="Path to an existing model weight file to continue training from.")
    parser.add_argument("--resume-from", default=None, help="Alias of --load-model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], "--loss_stage", args.loss_stage]
    from config import Config
    from train import Trainer
    sys.argv = original_argv

    cfg = Config()
    cfg.modelName = args.model_name
    cfg.expName = args.exp_name
    cfg.loss_stage = args.loss_stage
    cfg.trainDataPath = args.train_root
    cfg.valDataPath = args.val_root
    cfg.maxEpoch = args.epochs
    cfg.batchSize = args.batch_size
    cfg.device = args.device
    cfg.numWorkers = args.num_workers
    cfg.baseLR = args.lr
    cfg.modelLoadPath = args.load_model or args.resume_from
    cfg.checkpointPath = args.checkpoint_root
    cfg.saverPath = os.path.join(args.checkpoint_root, args.exp_name)
    os.makedirs(cfg.saverPath, exist_ok=True)
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
