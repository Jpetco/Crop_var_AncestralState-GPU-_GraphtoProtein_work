"""Compare first-party source against a SHA-verified frozen Mini release.

Qualification dependencies and full replay command are listed in docs/SOURCE_AUDIT.md.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tokenize
from xml.etree import ElementTree
from zipfile import ZipFile

from tree_sitter import Language, Parser
import tree_sitter_cpp

ROOT = Path(__file__).resolve().parents[1]
BUILD = {"setup.py", "native/build_phylo.py"}
BASELINE = "5453f4d05fd9109dfbe4961f751c00cd499be63e0332e0a53defc31639c95d4f"
PREFIX = "FastESTSFS-Mini-0.4.0/"
PARSER = Parser(Language(tree_sitter_cpp.language()))
METRICS = ("physical", "nonblank", "noncomment_nonblank")
NATIVE_FLAGS = ["-x", "c++", "-std=c++17", "-fopenmp", "-Wall", "-Wextra", "-Wpedantic",
                "-fsyntax-only"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def python_source(data):
    lines = data.decode().splitlines()
    # A trailing comment cannot empty a code line. Tokenization protects literals.
    for token in tokenize.generate_tokens(io.StringIO(data.decode()).readline):
        if token.type == tokenize.COMMENT:
            row, col = token.start
            lines[row - 1] = lines[row - 1][:col]

    def definitions(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            name = prefix
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}."
                if not isinstance(child, ast.ClassDef):
                    start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                    yield name[:-1], start, child.end_lineno
            if isinstance(child, ast.Lambda):
                yield f"{prefix}<lambda>", child.lineno, child.end_lineno
            yield from definitions(child, name)

    return lines, list(definitions(ast.parse(data)))


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


def native_source(data):
    # Replace two toolchain qualifiers solely for parsing signatures as ISO C++.
    # Equal byte spans keep positions valid for comments and the original source.
    expanded = re.sub(rb"\b(__global__|PHYLO_INLINE)\b",
                      lambda m: b"inline".ljust(len(m[0])), data)
    tree = PARSER.parse(expanded)
    clean = bytearray(data)
    definitions = []
    for node in walk(tree.root_node):
        if node.type == "comment":
            start, end = node.start_byte, node.end_byte
            clean[start:end] = re.sub(rb"[^\r\n]", b" ", data[start:end])
        elif node.type == "lambda_expression":
            decl = node.parent.child_by_field_name("declarator")
            name = decl.text.decode() if decl is not None else "<lambda>"
            definitions.append((name, node.start_point.row + 1, node.end_point.row + 1))
        elif node.type == "function_definition":
            decl = node.child_by_field_name("declarator")
            while decl is not None and decl.child_by_field_name("declarator") is not None:
                decl = decl.child_by_field_name("declarator")
            if decl is None:
                raise ValueError(f"Unrecognized function at {node.start_point}")
            name = data[decl.start_byte:decl.end_byte].decode()
            parent = node.parent
            while parent is not None:
                if parent.type in ("struct_specifier", "class_specifier"):
                    scope = parent.child_by_field_name("name")
                    name = f"{scope.text.decode()}::{name}"
                parent = parent.parent
            definitions.append((name, node.start_point.row + 1, node.end_point.row + 1))
    return clean.decode().splitlines(), definitions


def inspect_source(name, data):
    lines = data.splitlines(keepends=True)
    clean, definitions = python_source(data) if name.endswith(".py") else native_source(data)
    functions = {}
    for func, start, end in definitions:
        if func in functions:
            raise ValueError(f"Duplicate definition {name}:{func}")
        functions[func] = {"span": [start, end], "sha256": sha(b"".join(lines[start-1:end]))}
    return {"physical": len(lines), "nonblank": sum(bool(line.strip()) for line in lines),
            "noncomment_nonblank": sum(bool(line.strip()) for line in clean),
            "sha256": sha(data), "functions": functions}


def metrics(files):
    rows = list(files)
    return {metric: sum(value[metric] for value in rows) for metric in METRICS}


def source_files(root):
    # Same file scope as qualification/release.py. Directories and generated binaries
    # belong outside native/. Never silently exclude a newly introduced source file.
    return sorted(p for p in (*root.glob("est_sfs_accel/*.py"), *root.glob("native/*"),
                              root / "setup.py") if p.is_file())


def inventory(root):
    files = {str(p.relative_to(root)): inspect_source(str(p), p.read_bytes())
             for p in source_files(root)}
    return {"runtime": metrics(v for k, v in files.items() if k not in BUILD),
            "build": metrics(v for k, v in files.items() if k in BUILD), "files": files}


def run(argv, root):
    return subprocess.run(argv, cwd=root, text=True, capture_output=True, check=False)


def static_checks(root):
    names = [str(p.relative_to(root)) for p in source_files(root)]
    py = [p for p in names if p.endswith(".py")]
    native = [p for p in names if not p.endswith(".py")]
    result = run(["ruff", "check", "--isolated", "--no-cache", "--select", "E4,E7,E9,F,B",
                  "--output-format", "json", *py], root)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    diagnostics = [{"file": str(Path(item["filename"]).relative_to(root)), "code": item["code"],
                    "line": item["location"]["row"], "message": item["message"]}
                   for item in json.loads(result.stdout)]
    fmt = run(["ruff", "format", "--isolated", "--no-cache", "--check",
               "--output-format", "concise", *py], root)
    if fmt.returncode not in (0, 1):
        raise RuntimeError(fmt.stderr)
    yapf_changes = []
    for file in py:
        formatted = run(["yapf", "--style=google", file], root)
        formatted.check_returncode()
        if formatted.stdout != (root / file).read_text():
            yapf_changes.append(file)
    replacements = {}
    for file in native:
        fmt_cpp = run(["clang-format", "--style=Google", "--output-replacements-xml", file], root)
        fmt_cpp.check_returncode()
        replacements[file] = len(ElementTree.fromstring(fmt_cpp.stdout).findall("replacement"))
    gcc = {}
    for file in ("native/engine.cpp", "native/phylo_cpu.cc"):
        result = run(["g++", *NATIVE_FLAGS, file], root)
        result.check_returncode()
        gcc[file] = result.stderr.splitlines()
    return {"ruff_diagnostics": diagnostics, "ruff_format_check": fmt.stdout.splitlines(),
            "yapf_google_would_change": yapf_changes,
            "clang_format_google_replacements": replacements, "g++_flags": NATIVE_FLAGS,
            "g++_diagnostics": gcc}


def qualification_files(root, suffixes=(".py", ".cpp", ".slurm")):
    return {str(path.relative_to(root)): {"physical": len(path.read_bytes().splitlines()),
                                          "sha256": sha(path.read_bytes())}
            for folder in ("qualification", "tests") for path in sorted((root / folder).glob("*"))
            if path.suffix in suffixes}


def compare_functions(before, after):
    changes = {}
    for path in sorted(before.keys() | after.keys()):
        old = before.get(path, {}).get("functions", {})
        new = after.get(path, {}).get("functions", {})
        changes[path] = {}
        for name in sorted(old.keys() | new.keys()):
            if name not in old:
                state = "added"
            elif name not in new:
                state = "removed or renamed"
            else:
                state = "identical" if old[name]["sha256"] == new[name]["sha256"] else "edited"
            changes[path][name] = state
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--static", action="store_true", help="Also run Ruff, clang-format and GCC")
    args = parser.parse_args()
    root = args.root.resolve()
    if sha(args.reference.read_bytes()) != BASELINE:
        raise ValueError("Expected the immutable Mini 0.4.0 release")
    result = {"reference_sha256": BASELINE}
    with tempfile.TemporaryDirectory() as tmp, ZipFile(args.reference) as ref:
        # Only extract reviewed first-party sources from the exact frozen ZIP.
        for member in ref.namelist():
            path = Path(member.removeprefix(PREFIX))
            if path == Path("setup.py") or path.parent in (Path("native"), Path("est_sfs_accel")) or (
                    path.parent in (Path("tests"), Path("qualification"))
                    and path.suffix in (".py", ".cpp", ".slurm", ".patch")):
                target = Path(tmp) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(ref.read(member))
        for key, folder in (("before", Path(tmp)), ("after", root)):
            result[key] = inventory(folder)
            result[key]["nonruntime_code"] = qualification_files(folder)
            result[key]["archived_qualification_patches"] = qualification_files(folder, (".patch",))
            if args.static:
                result[key]["static"] = static_checks(folder)
    if args.static:
        result["tools"] = {name: run([name, "--version"], root).stdout.splitlines()[0]
                           for name in ("g++", "ruff", "yapf", "clang-format")}
    result["function_comparison"] = compare_functions(result["before"]["files"],
                                                      result["after"]["files"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k]["runtime"] for k in ("before", "after")}))


if __name__ == "__main__":
    main()
