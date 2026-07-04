from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from rf_t4_research.config import load_yaml
from rf_t4_research.utils.io import ensure_dir, write_json


def _sources_from_profile(
    datasets_config: str | Path,
    profile: str,
    *,
    include_disabled: bool,
    include_mixed: bool,
) -> list[dict[str, Any]]:
    cfg = load_yaml(datasets_config)
    profiles = cfg.get("profiles", {})
    if profile not in profiles:
        raise KeyError(f"Unknown dataset profile {profile!r}. Available: {sorted(profiles)}")
    sources = profiles[profile].get("sources", [])
    selected: list[dict[str, Any]] = []
    for source in sources:
        if not include_disabled and not source.get("enabled", False):
            continue
        if not include_mixed and source.get("real_world") == "mixed":
            continue
        selected.append(source)
    return selected


def _copytree_merge(src: Path, dst: Path) -> None:
    ensure_dir(dst)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            _copytree_merge(item, target)
        elif not target.exists():
            shutil.copy2(item, target)


def _download_with_cli(slug: str, dest: Path, unzip: bool) -> tuple[bool, str]:
    exe = shutil.which("kaggle")
    if not exe:
        return False, "kaggle CLI not found"
    cmd = [exe, "datasets", "download", "-d", slug, "-p", str(dest)]
    if unzip:
        cmd.append("--unzip")
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return proc.returncode == 0, proc.stdout


def _download_with_kagglehub(slug: str, dest: Path) -> tuple[bool, str]:
    try:
        import kagglehub
    except Exception as exc:
        return False, f"kagglehub not available: {exc}"
    try:
        cached = Path(kagglehub.dataset_download(slug))
        _copytree_merge(cached, dest)
        return True, f"downloaded via kagglehub cache: {cached}"
    except Exception as exc:
        return False, f"kagglehub download failed: {exc}"


def download_sources(
    sources: list[dict[str, Any]],
    raw_dir: str | Path,
    *,
    unzip: bool = True,
    dry_run: bool = False,
    strict: bool = False,
) -> list[dict[str, Any]]:
    raw = ensure_dir(raw_dir)
    results: list[dict[str, Any]] = []
    for source in sources:
        source_id = source["id"]
        slug = source["slug"]
        dest = ensure_dir(raw / source_id)
        status = {
            "id": source_id,
            "slug": slug,
            "destination": str(dest),
            "ok": False,
            "message": "",
        }
        if dry_run:
            status["ok"] = True
            status["message"] = f"kaggle datasets download -d {slug} -p {dest} --unzip"
            results.append(status)
            continue
        if any(dest.iterdir()):
            status["ok"] = True
            status["message"] = "destination already contains files; skipped download"
            results.append(status)
            continue

        ok, message = _download_with_cli(slug, dest, unzip=unzip)
        if not ok:
            ok, hub_message = _download_with_kagglehub(slug, dest)
            message = f"{message}\n{hub_message}"
        status["ok"] = ok
        status["message"] = message
        results.append(status)
        if strict and not ok:
            break
    write_json(raw / "download_status.json", results)
    if strict and any(not item["ok"] for item in results):
        failed = [item["id"] for item in results if not item["ok"]]
        raise RuntimeError(f"Failed to download required datasets: {failed}")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download Kaggle RF datasets declared in configs/datasets.yaml")
    parser.add_argument("--datasets-config", default="configs/datasets.yaml")
    parser.add_argument("--profile", default="real_rf_stack")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--include-disabled", action="store_true")
    parser.add_argument("--include-mixed", action="store_true", help="Include mixed synthetic/OTA benchmarks such as RadioML2018.")
    parser.add_argument("--no-unzip", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Fail if any selected dataset cannot be downloaded.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sources = _sources_from_profile(
        args.datasets_config,
        args.profile,
        include_disabled=args.include_disabled,
        include_mixed=args.include_mixed,
    )
    if not sources:
        print("No sources selected. Check enabled flags or pass --include-mixed/--include-disabled.", file=sys.stderr)
        return 2
    results = download_sources(
        sources,
        args.raw_dir,
        unzip=not args.no_unzip,
        dry_run=args.dry_run,
        strict=args.strict,
    )
    for result in results:
        mark = "OK" if result["ok"] else "SKIP"
        print(f"[{mark}] {result['id']}: {result['message'].splitlines()[0]}")
    return 0 if all(item["ok"] for item in results) or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
