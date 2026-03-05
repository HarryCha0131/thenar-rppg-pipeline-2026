from __future__ import annotations

import argparse
from pathlib import Path

from src.io.session import find_latest_session
from src.pipeline.rppg_pipeline import PipelineConfig, RppgPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RGB+NIR rPPG 心率估測流程")
    parser.add_argument(
        "--session", type=str, default=None, help="session 目錄路徑（預設自動找最新）"
    )
    parser.add_argument("--rec-dir", type=str, default="rec", help="錄影資料根目錄")
    parser.add_argument("--output", type=str, default="outputs", help="輸出資料夾")
    parser.add_argument(
        "--methods",
        type=str,
        default="rgb,nir,fusion",
        help="啟用方法（以逗號分隔）：rgb,nir,fusion",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    if args.session is None:
        session_dir = find_latest_session(args.rec_dir)
    else:
        session_dir = Path(args.session)

    output_dir = Path(args.output) / session_dir.name
    config = PipelineConfig()
    pipeline = RppgPipeline(config)
    pipeline.run(session_dir, output_dir, methods)

    print(f"完成：{session_dir}")
    print(f"輸出：{output_dir}")


if __name__ == "__main__":
    main()
