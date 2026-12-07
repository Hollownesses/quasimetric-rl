"""Round 3 CLI. Run with the pinned OGBench Python."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runtime import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['index', 'select', 'small-run', 'report', 'verify'])
    parser.add_argument('--out', type=Path, default=Path('results/powderworld_round3_20261205'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--suite', choices=['existing','new','all'], default='all')
    parser.add_argument('--case', action='append')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--target', type=int)
    args = parser.parse_args()
    prepare()
    import json
    from round2 import save_json
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = out/'config.json'
    config_path=args.config or (frozen if frozen.is_file() else HERE/'config.json')
    cfg = json.loads(config_path.read_text())
    if frozen.exists() and json.loads(frozen.read_text()) != cfg:
        raise ValueError('Configuration differs from the frozen round. Use a fresh directory.')
    if not frozen.exists():
        save_json(frozen, cfg)
    if args.command == 'index':
        from full_data import build
        build(out/'public', cfg['public'], args.archive)
    elif args.command == 'small-run':
        from small import train
        train(args, out, cfg)
    elif args.command == 'select':
        from natural import select
        select(out,cfg)
    else:
        from round3_report import dispatch
        dispatch(args.command, out, cfg)


if __name__ == '__main__':
    main()
