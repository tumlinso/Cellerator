"""Compile a benchmark-only bridge using the existing adapter's Ninja commands."""

import argparse
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--module", choices=("allocation_pinned", "scheduled_slots"), default="allocation_pinned")
    args = parser.parse_args()
    build = args.build.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    commands = subprocess.check_output(
        ["ninja", "-t", "commands", "cellerator_python_torch_sell"], cwd=build, text=True
    ).splitlines()
    module_source = Path(__file__).with_name(f"{args.module}.cc").resolve()
    compile_line, = [line for line in commands if line.endswith("/python/bindings/torch_sell/python_module.cc")]
    compile_args = shlex.split(compile_line)
    object_file = output / f"{args.module}.o"
    binding_object = compile_args[compile_args.index("-o") + 1]
    compile_args[compile_args.index("-o") + 1] = str(object_file)
    compile_args[compile_args.index("-MF") + 1] = str(object_file) + ".d"
    compile_args[-1] = str(module_source)
    subprocess.run(compile_args, cwd=build, check=True)
    link_line, = [line for line in commands if " -o python/bindings/torch_sell/_torch_sell." in line]
    link_args = shlex.split(link_line)
    link_args = link_args[2:-2] if link_args[:2] == [":", "&&"] else link_args
    destination = Path(link_args[link_args.index("-o") + 1]).name.replace("_torch_sell.", f"_{args.module}.")
    link_args[link_args.index("-o") + 1] = str(output / destination)
    link_args[link_args.index(binding_object)] = str(object_file)
    subprocess.run(link_args, cwd=build, check=True)
    print(output / destination)


if __name__ == "__main__":
    main()
