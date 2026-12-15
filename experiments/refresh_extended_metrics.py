import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from other_methods.common.evaluate_centerline_folder import evaluate_folder as eval_centerline
from other_methods.common.evaluate_instance_folder import evaluate_folder as eval_instance

GT_ROOT = Path('E:/03_TestData/LifespanData/DataTest/ISDataset/patch/test')
GT_MASKS = GT_ROOT / 'masks'
GT_CENTERLINES = GT_ROOT / 'centerlines'
RUNS = PROJECT / 'experiments' / 'runs'


def has_pngs(path: Path) -> bool:
    return path.exists() and any(path.glob('*.png'))


def csv_has_columns(path: Path, columns: tuple[str, ...]) -> bool:
    if not path.exists():
        return False
    try:
        header = path.read_text(encoding='utf-8', errors='ignore').splitlines()[0]
    except Exception:
        return False
    return all(c in header for c in columns)


def should_skip(path: Path, columns: tuple[str, ...], missing_only: bool) -> bool:
    return bool(missing_only and csv_has_columns(path, columns))


def refresh_semantic(run: Path, dry_run: bool = False, missing_only: bool = False) -> list[str]:
    actions = []
    candidates = [
        (run / 'test_pred', run / 'test_eval'),
        (run / 'test' / 'test_pred', run / 'test' / 'test_eval'),
    ]
    for pred, eval_dir in candidates:
        seg_dir = pred / 'seg'
        cl_dir = pred / 'centerlines'
        if has_pngs(seg_dir):
            out = eval_dir / 'semantic_seg_eval.csv'
            if not should_skip(out, ('pq', 'sq', 'rq'), missing_only):
                actions.append(str(out.relative_to(PROJECT)))
                if not dry_run:
                    eval_instance(str(seg_dir), str(GT_MASKS), str(out))
        if has_pngs(cl_dir):
            out = eval_dir / 'semantic_centerline_eval.csv'
            if not should_skip(out, ('hd95_px', 'assd_px'), missing_only):
                actions.append(str(out.relative_to(PROJECT)))
                if not dry_run:
                    eval_centerline(str(cl_dir), str(GT_CENTERLINES), str(out), tolerance=1)
    return actions


def refresh_instance(run: Path, dry_run: bool = False, missing_only: bool = False) -> list[str]:
    actions = []
    mask_dir = run / 'masks'
    cl_dir = run / 'centerlines'
    eval_dir = run / 'eval'
    if has_pngs(mask_dir):
        out = eval_dir / 'instance_mask_eval.csv'
        if not should_skip(out, ('pq', 'sq', 'rq'), missing_only):
            actions.append(str(out.relative_to(PROJECT)))
            if not dry_run:
                eval_instance(str(mask_dir), str(GT_MASKS), str(out))
    if has_pngs(cl_dir):
        out = eval_dir / 'instance_centerline_eval.csv'
        if not should_skip(out, ('hd95_px', 'assd_px'), missing_only):
            actions.append(str(out.relative_to(PROJECT)))
            if not dry_run:
                eval_centerline(str(cl_dir), str(GT_CENTERLINES), str(out), tolerance=1)
    return actions


def main() -> None:
    parser = argparse.ArgumentParser(description='Refresh semantic and instance eval CSVs with HD95/ASSD/PQ metrics.')
    parser.add_argument('--runs-root', default=str(RUNS))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--limit', type=int, default=0, help='Only process first N runs for smoke testing.')
    parser.add_argument('--missing-only', action='store_true', help='Skip eval CSVs that already contain the extended metric columns.')
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    actions = []
    processed = 0
    for run in sorted([p for p in runs_root.iterdir() if p.is_dir()]):
        run_actions = []
        run_actions.extend(refresh_semantic(run, args.dry_run, args.missing_only))
        run_actions.extend(refresh_instance(run, args.dry_run, args.missing_only))
        if run_actions:
            processed += 1
            actions.extend(run_actions)
            print(f'{run.name}: {len(run_actions)} file(s)')
            if args.limit and processed >= args.limit:
                break
    print(f'total_eval_files={len(actions)}')


if __name__ == '__main__':
    main()

