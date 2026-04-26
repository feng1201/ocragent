#!/usr/bin/env python3
"""
Watch a growing file, report download progress, and run a command once the file
reaches the expected size.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def format_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def format_seconds(seconds: float | None) -> str:
    if seconds is None or seconds == float("inf"):
        return "unknown"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def append_log(log_path: Path, message: str):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(status_path: Path, payload: dict):
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch a download file and run a command after completion.")
    parser.add_argument("--download-file", required=True, help="Path to the file being downloaded.")
    parser.add_argument("--expected-size", required=True, type=int, help="Expected final size in bytes.")
    parser.add_argument("--progress-log", required=True, help="Log file where progress lines will be written.")
    parser.add_argument("--status-json", default="", help="Optional JSON file with the latest progress snapshot.")
    parser.add_argument("--poll-interval", type=float, default=10.0, help="Polling interval in seconds.")
    parser.add_argument(
        "--stall-timeout",
        type=float,
        default=300.0,
        help="Warn if the file size has not changed for this many seconds.",
    )
    parser.add_argument("--command-log", default="", help="Optional log file for the command that runs after download.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to run after `--`.")
    return parser.parse_args()


def monitor_download(args: argparse.Namespace) -> None:
    download_path = Path(args.download_file)
    log_path = Path(args.progress_log)
    status_path = Path(args.status_json) if args.status_json else None

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("You must provide a command to run after `--`.")

    start_time = time.time()
    last_size = download_path.stat().st_size if download_path.exists() else 0
    last_change_time = start_time
    last_warn_time = 0.0

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    append_log(log_path, f"Watching `{download_path}` until it reaches {format_bytes(args.expected_size)}.")

    while True:
        now = time.time()
        size = download_path.stat().st_size if download_path.exists() else 0
        if size != last_size:
            last_change_time = now
            last_size = size

        progress = min(100.0, size * 100.0 / args.expected_size) if args.expected_size else 0.0
        elapsed = max(now - start_time, 1e-6)
        speed = size / elapsed
        remaining = max(0, args.expected_size - size)
        eta = remaining / speed if speed > 0 else None

        status = {
            "download_file": str(download_path),
            "expected_size": args.expected_size,
            "current_size": size,
            "progress_percent": progress,
            "elapsed_seconds": elapsed,
            "bytes_per_second": speed,
            "eta_seconds": eta,
            "last_change_seconds_ago": now - last_change_time,
            "finished": size >= args.expected_size,
        }
        if status_path:
            write_status(status_path, status)

        append_log(
            log_path,
            (
                f"Progress {progress:.2f}% | {format_bytes(size)} / {format_bytes(args.expected_size)} "
                f"| speed {format_bytes(int(speed))}/s | ETA {format_seconds(eta)}"
            ),
        )

        if size >= args.expected_size:
            break

        if args.stall_timeout > 0 and now - last_change_time >= args.stall_timeout and now - last_warn_time >= args.stall_timeout:
            append_log(
                log_path,
                f"Warning: no file growth detected for {format_seconds(now - last_change_time)}.",
            )
            last_warn_time = now

        time.sleep(args.poll_interval)

    append_log(log_path, "Download complete. Starting follow-up command.")

    command_log = Path(args.command_log) if args.command_log else None
    if command_log:
        command_log.parent.mkdir(parents=True, exist_ok=True)
        command_log.write_text("", encoding="utf-8")

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        if command_log:
            with command_log.open("a", encoding="utf-8") as f:
                f.write(line)

    return_code = process.wait()
    append_log(log_path, f"Follow-up command finished with exit code {return_code}.")
    if return_code != 0:
        raise SystemExit(return_code)


def main():
    args = parse_args()
    try:
        monitor_download(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()

