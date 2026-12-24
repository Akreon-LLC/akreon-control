# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0
"""Render direct project includes at group and header level with Clang and Graphviz."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = Path("include/akreon/control")
GROUPS = {
    "control_traits.hpp": "Model contracts",
    "model/state_space.hpp": "State space",
    "model/plant_model.hpp": "Plant ports",
    "model/discretization.hpp": "Discretization",
    "feedback": "State feedback",
    "feedback/gain_recovery.hpp": "Gain recovery",
    "estimation": "Observers",
}

# Keep the shared gain helpers visible in both synthesis views.
FOCUS = {
    "models": ("model/*.hpp", "control_traits.hpp"),
    "feedback": ("feedback/*.hpp", "model/plant_model.hpp", "model/state_space.hpp"),
    "estimation": (
        "estimation/*.hpp",
        "feedback/gain_recovery.hpp",
        "model/plant_model.hpp",
        "model/state_space.hpp",
    ),
}


def group(header):
    """Group by responsibility, omitting the umbrella from the overview."""
    if str(header) == "control.hpp":
        return None
    for key in (str(header), header.parts[0]):
        if key in GROUPS:
            return GROUPS[key]
    raise ValueError(f"Assign {header} to an architecture group")


def dependencies(includes):
    """Trace each header independently so include guards cannot hide edges."""
    headers = {
        path: path.relative_to(ROOT / HEADERS).as_posix()
        for path in (ROOT / HEADERS).rglob("*.hpp")
    }
    edges = set()
    for path, source in headers.items():
        trace = subprocess.run(
            [
                "clang++",
                "-std=c++2c",
                "-Iinclude",
                *(f"-I{path}" for path in includes),
                "-E",
                "-H",
                "-fshow-skipped-includes",
                "-o",
                "/dev/null",
                str(path),
            ],
            cwd=ROOT,
            stderr=subprocess.PIPE,
            text=True,
        )
        if trace.returncode:
            raise SystemExit(trace.stderr)
        # Clang prefixes direct includes with one dot, nested includes with more.
        for line in trace.stderr.splitlines():
            if line.startswith(". "):
                target = headers.get((ROOT / line[2:]).resolve())
                if target:
                    edges.add((source, target))
    return set(headers.values()), edges


def node_style(node):
    """Use the same colors for a group and its individual headers."""
    category = group(Path(node)) if node.endswith(".hpp") else node
    if category == "State feedback":
        return ' [fillcolor="#ffedcb", color="#ae6818"]'
    if category == "Observers":
        return ' [fillcolor="#e5ebff", color="#5369ab"]'
    if category == "Gain recovery":
        return ' [fillcolor="#edf1f6", color="#8796a5"]'
    return ""


def render(output, nodes, edges, *, compact=False):
    """Render a stable selection of nodes and every edge between them."""
    graph = [
        "digraph Architecture {",
        'graph [bgcolor="white", pad=0.25, nodesep=0.4, ranksep=0.48]',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", '
        'fillcolor="#e6f4f2", color="#268079", fontcolor="#123943",margin="0.18,0.10"]',
        'edge [color="#536c83", arrowsize=0.7]',
    ]
    for node in sorted(nodes):
        label = f' [label="{Path(node).name}"]' if compact else ""
        graph.append(f'"{node}"{node_style(node)}{label}')
    for source, target in sorted(edges):
        if source in nodes and target in nodes:
            graph.append(f'"{source}" -> "{target}"')
    graph.append("}")
    svg = subprocess.check_output(["dot", "-Tsvg"], input="\n".join(graph).encode())
    output.write_bytes(svg)


def main():
    """Derive the overview, full graph and focused views from one Clang pass."""
    docs = ROOT / "docs"
    images = docs / "images"
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("linalg", "convex"):
        parser.add_argument(
            f"--{name}-include",
            type=Path,
            default=ROOT.parent / f"akreon-{name}/include",
            help=f"Directory containing akreon/{name} (defaults to sibling checkout)",
        )
    args = parser.parse_args()
    includes = []
    for name, path in (
        ("linalg", args.linalg_include),
        ("convex", args.convex_include),
    ):
        if not (path / f"akreon/{name}/{name}.hpp").is_file():
            parser.error(f"Pass --{name}-include with the {name} include directory")
        includes.append(path.resolve())
    headers, edges = dependencies(includes)
    images.mkdir(exist_ok=True)
    groups = {name: group(Path(name)) for name in headers}
    grouped = {(groups[a], groups[b]) for a, b in edges if groups[a] != groups[b]}
    views = {}
    for name, patterns in FOCUS.items():
        selected = set()
        for pattern in patterns:
            matches = {h for h in headers if Path(h).match(pattern)}
            if not matches:
                raise ValueError(f"No headers match {pattern} in {name}")
            selected.update(matches)
        views[name] = selected

    visible = {edge for edge in grouped if None not in edge}
    render(images / "architecture.svg", set(groups.values()) - {None}, visible)
    render(docs / "headers.svg", headers, edges)
    for name, selected in views.items():
        render(images / f"{name}.svg", selected, edges, compact=True)


if __name__ == "__main__":
    main()
