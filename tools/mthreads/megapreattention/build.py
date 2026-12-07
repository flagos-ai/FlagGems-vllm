# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the Moore Threads MP31 MegaPreAttention sidecars offline."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
MUSA_FLAGS = (
    "--offload-arch=mp_31",
    "-Od3",
    "-O2",
    "-DNDEBUG",
    "-fno-strict-aliasing",
    "-std=c++17",
    "-fPIC",
    "-shared",
)
TME_COPY = Path("mute/atom/copy_traits_mp31_tme.hpp")
TME_MAINLOOP = Path("mutlass/gemm/collective/mp31_mma_tme_sqmma_ss_warpspecialized.hpp")


def checksum(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_mutlass(mutlass, presets):
    for relative, expected in presets["mutlass_headers"].items():
        root = mutlass / relative
        headers = sorted(path for path in root.rglob("*") if path.is_file())
        tree = sha256()
        for path in headers:
            tree.update(
                f"{checksum(path)}  {path.relative_to(root).as_posix()}\n".encode()
            )
        if len(headers) != expected["files"] or tree.hexdigest() != expected["sha256"]:
            raise ValueError(
                f"Unexpected MUTLASS headers in {root}. "
                f"Use commit {presets['mutlass_commit']}."
            )
    if not (mutlass / "LICENSE").is_file():
        raise FileNotFoundError(mutlass / "LICENSE")


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected MUTLASS overlay anchor {before!r}")
    return text.replace(before, after)


def cache_hint_source(source):
    defaults = "".join(
        f"#ifndef MP31_MEGA_TME_{operand}_{level}\n"
        f"#define MP31_MEGA_TME_{operand}_{level} 2\n"
        "#endif\n"
        for operand in ("A", "B")
        for level in ("INNER", "OUTER")
    )
    source = replace_once(
        source, "using namespace mute;\n\n", f"using namespace mute;\n\n\n{defaults}\n"
    )
    for operand in ("A", "B"):
        hints = (
            "make_tme_copy<\n"
            f"        static_cast<TME::CacheHint>(MP31_MEGA_TME_{operand}_INNER),\n"
            f"        static_cast<TME::CacheHint>(MP31_MEGA_TME_{operand}_OUTER)>("
        )
        for prefix in (
            f"using TME_{operand} = decltype(",
            f"typename Params::TME_{operand} tme_load_{operand.lower()} = ",
        ):
            source = replace_once(source, prefix + "make_tme_copy(", prefix + hints)
    return source


def write_overlays(mutlass, folder):
    include = mutlass / "include"
    prefetch = folder / "prefetch64"
    cache = folder / "cache_hints"
    headers = (
        (
            prefetch / TME_COPY,
            replace_once(
                (include / TME_COPY).read_text(),
                "PrefetchSize::B128",
                "PrefetchSize::B64",
            ),
        ),
        (cache / TME_MAINLOOP, cache_hint_source((include / TME_MAINLOOP).read_text())),
    )
    for destination, source in headers:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source)
    return prefetch, cache


def build_variant(name, config, sdk, mutlass, overlays, artifacts, verify):
    kernel = SOURCE / config["kernel"]
    library = artifacts / f"{name}.so"
    sdk_lib = sdk / "lib"
    includes = [
        SOURCE / config["epilogue"],
        SOURCE / config["transport"],
        SOURCE / "include",
    ]
    for key, overlay in zip(("prefetch64", "cache_hints"), overlays):
        if config[key]:
            includes.append(overlay)
    includes.extend((mutlass / "include", mutlass / "tools/util/include"))
    command = [
        str(sdk / "bin/mcc"),
        *MUSA_FLAGS,
        *(f"-D{macro}" for macro in config["macros"]),
        *(f"-I{directory}" for directory in includes),
        "-x",
        "musa",
        kernel.name,
        f"-L{sdk_lib}",
        "-lmusart",
        f"-Wl,-rpath,{sdk_lib}",
        "-o",
        str(library),
    ]
    result = subprocess.run(
        command,
        cwd=kernel.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"Compilation failed for {name}\n{result.stdout}")
    actual = checksum(library)
    reference = config["reference_sha256"]
    if verify and actual != reference:
        raise ValueError(f"{name} produced {actual}, expected {reference}")
    print(f"{name} {actual}", flush=True)
    return name, {"sha256": actual, "reference_sha256": reference}


def run(args):
    # Keep the requested SDK path in ELF RUNPATH, including a versioned symlink.
    sdk = Path(os.path.abspath(args.musa_home))
    mutlass = args.mutlass_root.resolve(strict=True)
    output = args.output_dir.resolve()
    if os.path.lexists(output):
        raise FileExistsError(output)
    presets = json.loads((SOURCE / "presets.json").read_text())
    compiler_version = subprocess.check_output(
        [str(sdk / "bin/mcc"), "--version"], text=True
    )
    expected_version = f"mcc version {presets['musa_version']}"
    if expected_version not in compiler_version.splitlines():
        raise ValueError(f"Expected {expected_version}\n{compiler_version.strip()}")
    verify_mutlass(mutlass, presets)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".mp31-build-"
    ) as staging:
        scratch = Path(staging)
        objects = scratch / "objects"
        sidecars = scratch / "sidecars"
        objects.mkdir()
        sidecars.mkdir()
        overlays = write_overlays(mutlass, scratch)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            jobs = [
                executor.submit(
                    build_variant,
                    name,
                    config,
                    sdk,
                    mutlass,
                    overlays,
                    objects,
                    args.require_reference_hashes,
                )
                for name, config in presets["builds"].items()
            ]
            checksums = dict(job.result() for job in jobs)
        for filename, name in presets["aliases"].items():
            os.link(objects / f"{name}.so", sidecars / filename)
        shutil.copyfile(mutlass / "LICENSE", sidecars / "MUTLASS-LICENSE")
        manifest = {
            "musa_version": presets["musa_version"],
            "mutlass_commit": presets["mutlass_commit"],
            "builds": checksums,
            "libraries": presets["aliases"],
        }
        (sidecars / "build-manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        sidecars.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--musa-home", type=Path, required=True)
    parser.add_argument("--mutlass-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--require-reference-hashes", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
