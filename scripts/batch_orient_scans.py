import argparse
import json
import math
import os
import sys
import time
from functools import partial
from multiprocessing import get_context
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch
import trimesh

from scannormalizer.scan_inference import load_normalizer, normalize_scan, transform_scan
from scannormalizer.postprocessing import ScanPostprocessing

MAX_WORKERS = 12

_worker_normalizer = None


def _init_worker(checkpoint, device, points, sampling, deterministic, up_check):
    global _worker_normalizer
    torch.set_num_threads(1)
    _worker_normalizer = load_normalizer(
        checkpoint,
        device=device,
        points=points,
        sampling=sampling,
        deterministic=deterministic,
        up_check=up_check,
    )


def _pca_path(output_path, export_pca):
    if not export_pca:
        return None
    return output_path.with_name(f"{output_path.stem}_pca{output_path.suffix}")


def _up_check_note(up_check):
    if up_check is None:
        return ""
    if up_check["sign"] is None:
        return f" | up-check: no decision ({up_check['source']})"
    if up_check["overridden"]:
        return (
            f" | up-check: FLIPPED class {up_check['network_index']} "
            f"({up_check['source']}, strength {up_check['strength']})"
        )
    return f" | up-check: agrees ({up_check['source']})"


def _process_scan_task(
    task,
    orient_only,
    center_and_orient,
    save_matrix_npy,
    save_matrix_json,
    postprocessing,
    export_pca=False,
):
    scan_path, output_path = task
    start = time.perf_counter()
    postprocess_matrix = (
        postprocessing.matrix_for(classify_scan(scan_path)) if postprocessing else None
    )
    result = normalize_scan(
        scan_path,
        output_path,
        _worker_normalizer,
        pca_output_path=_pca_path(output_path, export_pca),
        orient_only=orient_only,
        center_and_orient=center_and_orient,
        postprocess_matrix=postprocess_matrix,
    )
    if save_matrix_npy is not None or save_matrix_json is not None:
        save_affine(
            result.matrix,
            result.center,
            result.scale,
            output_path,
            orient_only=orient_only,
            center_and_orient=center_and_orient,
            save_npy=save_matrix_npy,
            save_json=save_matrix_json,
        )
    elapsed = time.perf_counter() - start
    return output_path, result.rotation_index, _up_check_note(result.up_check), elapsed


def _process_pair_task(
    task,
    orient_only,
    center_and_orient,
    save_matrix_npy,
    save_matrix_json,
    postprocessing,
    export_pca=False,
):
    patient_dir, lower_path, upper_path, lower_output_path, upper_output_path = task
    start = time.perf_counter()
    result = normalize_scan(
        lower_path,
        lower_output_path,
        _worker_normalizer,
        pca_output_path=_pca_path(lower_output_path, export_pca),
        orient_only=orient_only,
        center_and_orient=center_and_orient,
        postprocess_matrix=(
            postprocessing.matrix_for("lower") if postprocessing else None
        ),
    )
    transform_scan(
        upper_path,
        upper_output_path,
        result.matrix,
        center=result.center,
        scale=result.scale,
        orient_only=orient_only,
        center_and_orient=center_and_orient,
    )
    if save_matrix_npy is not None or save_matrix_json is not None:
        save_affine(
            result.matrix,
            result.center,
            result.scale,
            lower_output_path,
            orient_only=orient_only,
            center_and_orient=center_and_orient,
            save_npy=save_matrix_npy,
            save_json=save_matrix_json,
        )
        save_affine(
            result.matrix,
            result.center,
            result.scale,
            upper_output_path,
            orient_only=orient_only,
            center_and_orient=center_and_orient,
            save_npy=save_matrix_npy,
            save_json=save_matrix_json,
        )
    elapsed = time.perf_counter() - start
    return (
        patient_dir,
        lower_output_path,
        upper_output_path,
        result.rotation_index,
        _up_check_note(result.up_check),
        elapsed,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Orient every STL scan under an input directory and render QA plots."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--points", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sampling", choices=("fps", "random"), default="fps")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Farthest point sampling over all the scan vertices from a fixed start index "
            "(no random 64k candidate subset, no random FPS start), so reruns give the same matrices. "
            "Samples the checkpoint's point count (16384 for the current model) unless --points is given."
        ),
    )
    parser.add_argument(
        "--up-check",
        action="store_true",
        help=(
            "Decide the occlusal (Z) sign from the mesh surface: the summed face normals "
            "for open scans, the flat base for closed ones. When it disagrees with the "
            "model, the best class with the right Z sign is used instead."
        ),
    )
    parser.add_argument(
        "--export-pca",
        action="store_true",
        help="Also write the PCA-aligned scan as <scan>_pca.stl next to each oriented scan.",
    )
    parser.add_argument(
        "--orient-only",
        action="store_true",
        help="Apply only the predicted orientation matrix to output scans; do not center or scale them to the unit sphere.",
    )
    parser.add_argument(
        "--center-and-orient",
        action="store_true",
        help="Translate each scan to the origin and apply the orientation matrix without scaling to the unit sphere.",
    )
    parser.add_argument(
        "--preserve-occlusion",
        action="store_true",
        help="Infer the transform from each patient lower.stl and apply the same transform to the sibling upper.stl.",
    )
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render QA contact sheets after orienting scans. Disabled by default.",
    )
    parser.add_argument("--plots-per-image", type=int, default=40)
    parser.add_argument("--render-mode", choices=("surface", "points"), default="points")
    parser.add_argument("--render-points", type=int, default=5000)
    parser.add_argument("--render-faces", type=int, default=10000)
    parser.add_argument("--point-size", type=float, default=2)
    parser.add_argument(
        "--save-matrix-npy",
        nargs="?",
        const=True,
        default=None,
        metavar="PATH",
        help=(
            "Save the transformation matrix as a .npy file. Optionally pass an output path: "
            "a file path, or a directory to write <scan>.npy into. "
            "When no path is given, it is saved alongside each transformed scan."
        ),
    )
    parser.add_argument(
        "--save-matrix-json",
        nargs="?",
        const=True,
        default=None,
        metavar="PATH",
        help=(
            "Save the transformation matrix as a JSON file. Optionally pass an output path: "
            "a file path, or a directory to write <scan>.json into. "
            "When no path is given, it is saved alongside each transformed scan."
        ),
    )
    parser.add_argument(
        "--postprocessing",
        type=Path,
        default=None,
        metavar="YAML",
        help=(
            "Optional YAML file with extra rotations to apply after alignment, in the "
            "aligned reference frame. Supports a top-level 'transforms' list and/or "
            "'lower'/'upper' sections; each transform is 'type: rotate' with 'axis' and "
            "'angle_deg'. With --preserve-occlusion the 'lower' rotations are used for "
            "both scans."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Number of parallel worker processes (capped at {MAX_WORKERS}). Defaults to all available cores, up to the cap.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.orient_only and args.center_and_orient:
        raise RuntimeError("Choose either --orient-only or --center-and-orient")
    if args.deterministic and args.sampling != "fps":
        raise RuntimeError("--deterministic uses farthest point sampling; it can't be combined with --sampling random")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if args.plot_only:
        qa_start = time.perf_counter()
        output_paths = find_stl_files(output_dir, exclude_dir=output_dir / "qa")
        if not output_paths:
            raise RuntimeError(f"No oriented STL scans found under {output_dir}")
        render_contact_sheets(
            output_paths,
            output_dir / "qa",
            output_dir,
            args.plots_per_image,
            args.render_points,
            args.render_faces,
            args.render_mode,
            args.point_size,
        )
        qa_elapsed = time.perf_counter() - qa_start
        print(f"QA images saved under {output_dir / 'qa'} ({qa_elapsed:.1f}s)", flush=True)
        return

    if args.checkpoint is None:
        raise RuntimeError("--checkpoint is required unless --plot-only is used")

    scans = find_stl_files(input_dir)
    if not scans:
        raise RuntimeError(f"No STL scans found under {input_dir}")

    postprocessing = (
        ScanPostprocessing.load(args.postprocessing) if args.postprocessing else None
    )

    available_cores = os.cpu_count() or 1
    requested_workers = args.workers if args.workers is not None else MAX_WORKERS
    workers = max(1, min(requested_workers, available_cores, MAX_WORKERS))

    output_paths = []
    init_args = (
        args.checkpoint,
        args.device,
        args.points,
        args.sampling,
        args.deterministic,
        args.up_check,
    )
    context = get_context("spawn")
    if args.deterministic:
        print("sampling: deterministic FPS over all vertices (start index 0)", flush=True)
    if args.up_check:
        print("up-check: occlusal sign from the mesh surface overrides the model", flush=True)
    processing_start = time.perf_counter()

    if args.preserve_occlusion:
        pairs = find_occlusion_pairs(scans)
        tasks = []
        for patient_dir, lower_path, upper_path in pairs:
            lower_output_path = output_dir / lower_path.relative_to(input_dir)
            upper_output_path = output_dir / upper_path.relative_to(input_dir)
            tasks.append((patient_dir, lower_path, upper_path, lower_output_path, upper_output_path))

        worker_fn = partial(
            _process_pair_task,
            orient_only=args.orient_only,
            center_and_orient=args.center_and_orient,
            save_matrix_npy=args.save_matrix_npy,
            save_matrix_json=args.save_matrix_json,
            postprocessing=postprocessing,
            export_pca=args.export_pca,
        )
        with context.Pool(processes=workers, initializer=_init_worker, initargs=init_args) as pool:
            for index, (
                patient_dir, lower_output_path, upper_output_path, rotation_index, note, elapsed
            ) in enumerate(pool.imap(worker_fn, tasks), start=1):
                output_paths.extend([lower_output_path, upper_output_path])
                print(
                    f"[{index}/{len(pairs)}] {patient_dir.relative_to(input_dir)} lower+upper "
                    f"| rotation_class {rotation_index}{note} | {elapsed:.2f}s",
                    flush=True,
                )
    else:
        tasks = [(scan_path, output_dir / scan_path.relative_to(input_dir)) for scan_path in scans]

        worker_fn = partial(
            _process_scan_task,
            orient_only=args.orient_only,
            center_and_orient=args.center_and_orient,
            save_matrix_npy=args.save_matrix_npy,
            save_matrix_json=args.save_matrix_json,
            postprocessing=postprocessing,
            export_pca=args.export_pca,
        )
        with context.Pool(processes=workers, initializer=_init_worker, initargs=init_args) as pool:
            for index, (output_path, rotation_index, note, elapsed) in enumerate(
                pool.imap(worker_fn, tasks), start=1
            ):
                output_paths.append(output_path)
                print(
                    f"[{index}/{len(scans)}] {output_path.relative_to(output_dir)} "
                    f"| rotation_class {rotation_index}{note} | {elapsed:.2f}s",
                    flush=True,
                )

    processing_elapsed = time.perf_counter() - processing_start

    qa_elapsed = 0.0
    if args.render:
        qa_start = time.perf_counter()
        render_contact_sheets(
            output_paths,
            output_dir / "qa",
            output_dir,
            args.plots_per_image,
            args.render_points,
            args.render_faces,
            args.render_mode,
            args.point_size,
        )
        qa_elapsed = time.perf_counter() - qa_start

    print(f"oriented {len(output_paths)} scans into {output_dir}", flush=True)
    print(
        f"processing took {processing_elapsed:.1f}s with {workers} worker(s), "
        f"QA rendering took {qa_elapsed:.1f}s, total {processing_elapsed + qa_elapsed:.1f}s",
        flush=True,
    )
    if args.render:
        print(f"QA images saved under {output_dir / 'qa'}", flush=True)


def find_stl_files(root, exclude_dir=None):
    root = root.resolve()
    exclude_dir = exclude_dir.resolve() if exclude_dir is not None else None
    paths = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".stl":
            continue
        if exclude_dir is not None and exclude_dir in path.resolve().parents:
            continue
        paths.append(path)
    return sorted(paths)


def find_occlusion_pairs(scans):
    by_patient = {}
    for scan_path in scans:
        scan_type = classify_scan(scan_path)
        if scan_type is None:
            continue
        by_patient.setdefault(scan_path.parent, {}).setdefault(scan_type, []).append(scan_path)

    if not by_patient:
        raise RuntimeError(
            "--preserve-occlusion requires lower/mandibular and upper/maxillary scans "
            "in each patient folder"
        )

    pairs = []
    invalid = []
    for patient_dir, named_paths in sorted(by_patient.items()):
        lower_paths = named_paths.get("lower", [])
        upper_paths = named_paths.get("upper", [])
        if len(lower_paths) != 1 or len(upper_paths) != 1:
            invalid.append(patient_dir)
            continue
        pairs.append((patient_dir, lower_paths[0], upper_paths[0]))

    if invalid:
        formatted = ", ".join(str(path) for path in invalid)
        raise RuntimeError(
            "Expected exactly one lower/mandibular scan and one upper/maxillary scan "
            f"in patient folder(s): {formatted}"
        )

    return pairs


def classify_scan(scan_path):
    name = scan_path.name.lower()
    is_lower = "lower" in name or "mandibular" in name
    is_upper = "upper" in name or "maxillary" in name
    if is_lower and is_upper:
        raise RuntimeError(f"Ambiguous lower/upper scan name: {scan_path}")
    if is_lower:
        return "lower"
    if is_upper:
        return "upper"
    return None


def render_contact_sheets(
    mesh_paths,
    qa_dir,
    output_dir,
    plots_per_image,
    render_points,
    render_faces,
    render_mode,
    point_size,
):
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for QA plotting. Install requirements first."
        ) from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qa_dir.mkdir(parents=True, exist_ok=True)
    plots_per_image = max(1, plots_per_image)
    page_count = math.ceil(len(mesh_paths) / plots_per_image)

    for page_index in range(page_count):
        page_paths = mesh_paths[
            page_index * plots_per_image : (page_index + 1) * plots_per_image
        ]
        columns = min(5, len(page_paths))
        rows = math.ceil(len(page_paths) / columns)
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(4.0 * columns, 3.6 * rows),
            subplot_kw={"projection": "3d"},
        )
        axes = np.asarray(axes, dtype=object).reshape(-1)

        for axis, mesh_path in zip(axes, page_paths):
            plot_mesh(
                axis,
                mesh_path,
                mesh_path.relative_to(output_dir),
                render_points,
                render_faces,
                render_mode,
                point_size,
            )

        for axis in axes[len(page_paths) :]:
            axis.set_axis_off()

        figure.tight_layout()
        figure.savefig(qa_dir / f"oriented_scans_{page_index + 1:03d}.png", dpi=160)
        plt.close(figure)


def plot_mesh(axis, mesh_path, title, render_points, render_faces, render_mode, point_size):
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    points = np.asarray(mesh.vertices, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        axis.set_title(f"{title}\n(no vertices)", fontsize=8)
        axis.set_axis_off()
        return

    if render_mode == "surface" and len(mesh.faces) > 0:
        plot_surface(axis, points, np.asarray(mesh.faces), render_faces)
    else:
        plot_points(axis, points, render_points, point_size)

    set_equal_axes(axis, points)
    draw_axes(axis, points)
    axis.set_title(str(title), fontsize=8)
    axis.view_init(elev=18, azim=-55)


def plot_surface(axis, vertices, faces, render_faces):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if len(faces) > render_faces:
        rng = np.random.default_rng(0)
        faces = faces[rng.choice(len(faces), size=render_faces, replace=False)]

    surface = Poly3DCollection(
        vertices[faces],
        facecolor="#d8d8d8",
        edgecolor="none",
        alpha=0.96,
    )
    surface.set_sort_zpos(0)
    axis.add_collection3d(surface)


def plot_points(axis, points, render_points, point_size):
    if len(points) > render_points:
        rng = np.random.default_rng(0)
        points = points[rng.choice(len(points), size=render_points, replace=False)]

    axis.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=point_size,
        c=points[:, 2],
        cmap="viridis",
        alpha=0.85,
        linewidths=0,
    )


def set_equal_axes(axis, points):
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) / 2.0
    radius = max((maximum - minimum).max() / 2.0, 1e-3)

    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))
    axis.set_xlabel("X", color="red")
    axis.set_ylabel("Y", color="green")
    axis.set_zlabel("Z", color="blue")

def _resolve_matrix_path(dest, output_scan_path, suffix):
    if dest is True:
        return output_scan_path.with_suffix(suffix)
    dest = Path(dest)
    if dest.suffix:
        return dest
    return dest / (output_scan_path.stem + suffix)


def save_affine(
    matrix,
    center,
    scale,
    output_scan_path,
    orient_only=False,
    center_and_orient=False,
    save_npy=None,
    save_json=None,
):
    matrix = np.asarray(matrix, dtype=np.float32)
    center = None if center is None else np.asarray(center, dtype=np.float32)

    affine = np.eye(4, dtype=np.float32)

    if orient_only:
        affine[:3, :3] = matrix.T
    elif center_and_orient:
        affine[:3, :3] = matrix.T
        affine[:3, 3] = -(matrix.T @ center)
    else:
        affine[:3, :3] = matrix.T / scale
        affine[:3, 3] = -(matrix.T @ (center / scale))

    if save_npy is not None:
        npy_path = _resolve_matrix_path(save_npy, output_scan_path, ".npy")
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, affine)

    if save_json is not None:
        json_path = _resolve_matrix_path(save_json, output_scan_path, ".json")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as handle:
            json.dump(affine.tolist(), handle, indent=2)

def draw_axes(axis, points):
    span = points.max(axis=0) - points.min(axis=0)
    length = max(float(span.max()) * 0.6, 0.5)

    axis.plot([-length, length], [0, 0], [0, 0], color="red", linewidth=1.4)
    axis.plot([0, 0], [-length, length], [0, 0], color="green", linewidth=1.4)
    axis.plot([0, 0], [0, 0], [-length, length], color="blue", linewidth=1.4)
    axis.text(length, 0, 0, "+X", color="red", fontsize=8)
    axis.text(0, length, 0, "+Y", color="green", fontsize=8)
    axis.text(0, 0, length, "+Z", color="blue", fontsize=8)


if __name__ == "__main__":
    main()
