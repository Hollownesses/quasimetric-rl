"""Round 3 CLI. Run with the pinned OGBench Python."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runtime import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['index', 'public-smoke', 'public-launch', 'public-run', 'public-eval', 'public-status','public-check',
                                            'select', 'small-run', 'report', 'verify'])
    parser.add_argument('--out', type=Path, default=Path('results/powderworld_round3_20261205'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--suite', choices=['existing','new','all'], default='all')
    parser.add_argument('--case', action='append')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--target', type=int)
    parser.add_argument('--checkpoint', type=Path,
                        help='Public evaluation only. Use this saved checkpoint at --target.')
    parser.add_argument('--critic-encoding', choices=['original', 'shared'],
                        help='Public training only. Defaults to the mode stored in the common checkpoint.')
    parser.add_argument('--expect-cursor', type=int,
                        help='Public training only. Require this common checkpoint before updating.')
    args = parser.parse_args()
    if (args.critic_encoding is not None or args.expect_cursor is not None) and args.command not in ('public-run', 'public-launch'):
        parser.error('--critic-encoding and --expect-cursor require public-run or public-launch')
    if args.checkpoint is not None and (args.command != 'public-eval' or args.target is None):
        parser.error('--checkpoint requires public-eval with an explicit --target')
    if args.target is not None and args.target <= 0:
        parser.error('--target must be positive')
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
    if args.command == 'public-launch':
        import fcntl
        import shutil
        import subprocess
        folder=out/'public'
        folder.mkdir(exist_ok=True)
        with (folder/'.train.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print('The paired trainer is already running.')
                return
        command=[sys.executable,'-u',str(HERE/'run.py'),'public-run','--out',str(out),'--config',str(frozen)]
        if args.target:
            command+=['--target',str(args.target)]
        if args.critic_encoding is not None:
            command+=['--critic-encoding',args.critic_encoding]
        if args.expect_cursor is not None:
            command+=['--expect-cursor',str(args.expect_cursor)]
        if shutil.which('caffeinate'):
            command=['caffeinate','-i',*command]
        with (folder/'trainer.log').open('ab',buffering=0) as log:
            p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print(f'Started paired trainer (PID {p.pid}), logging to {folder}/trainer.log',flush=True)
    elif args.command == 'index':
        from full_data import build
        build(out/'public', cfg['public'], args.archive)
    elif args.command == 'public-check':
        from verification import public_check
        public_check(out,cfg)
    elif args.command.startswith('public-'):
        from public_train import dispatch
        dispatch(args, out, cfg)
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
