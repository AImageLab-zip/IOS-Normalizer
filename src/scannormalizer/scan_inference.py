from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh

from .dataset import (
    deterministic_farthest_point_sample,
    farthest_point_sample,
    normalize_points,
    pca_orient_points,
    random_point_sample,
)
from .model import ROTATION_CLASS_MATRICES, RotationNormalizer
from .up_check import up_sign_in_frame


@dataclass
class Normalizer:
    model: RotationNormalizer
    device: str
    points: int
    sampling: str
    deterministic: bool = False
    up_check: bool = False


@dataclass
class NormalizationResult:
    output_path: Path
    rotation_index: int
    logits: list[float]
    matrix: list[list[float]]
    center: list[float]
    scale: float
    pca_output_path: Path | None = None
    up_check: dict | None = None


@dataclass
class MatrixPrediction:
    matrix: list[list[float]]
    rotation_index: int
    logits: list[float]


def load_normalizer(
    checkpoint_path,
    device=None,
    points=None,
    sampling="fps",
    deterministic=False,
    up_check=False,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    sample_count = points or checkpoint.get("points")

    model = RotationNormalizer().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    return Normalizer(
        model=model,
        device=device,
        points=sample_count,
        sampling=sampling,
        deterministic=deterministic,
        up_check=up_check,
    )


def normalize_scan(
    scan_path,
    output_path,
    normalizer,
    pca_output_path=None,
    orient_only=False,
    center_and_orient=False,
    postprocess_matrix=None,
):
    scan_path = Path(scan_path)
    output_path = Path(output_path)
    pca_output_path = Path(pca_output_path) if pca_output_path is not None else None

    inference = _run_inference(scan_path, normalizer)
    mesh = inference["mesh"]

    matrix = inference["matrix"]
    if postprocess_matrix is not None:
        matrix = matrix @ torch.as_tensor(
            np.asarray(postprocess_matrix), dtype=matrix.dtype
        )

    if pca_output_path is not None:
        pca_output_path.parent.mkdir(parents=True, exist_ok=True)
        pca_mesh = mesh.copy()
        pca_mesh.vertices = _apply_transform(
            inference["points"],
            inference["basis"],
            inference["center"],
            inference["scale"],
            orient_only,
            center_and_orient,
        ).numpy()
        pca_mesh.export(pca_output_path)

    oriented_vertices = _apply_transform(
        inference["points"],
        matrix,
        inference["center"],
        inference["scale"],
        orient_only,
        center_and_orient,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.vertices = oriented_vertices.numpy()
    mesh.export(output_path)

    return NormalizationResult(
        output_path=output_path,
        rotation_index=inference["rotation_index"],
        logits=inference["logits"].tolist(),
        matrix=matrix.tolist(),
        center=inference["center"].tolist(),
        scale=float(inference["scale"].item()),
        pca_output_path=pca_output_path,
        up_check=inference["up_check"],
    )


def transform_scan(
    scan_path,
    output_path,
    matrix,
    center=None,
    scale=None,
    orient_only=False,
    center_and_orient=False,
    postprocess_matrix=None,
):
    scan_path = Path(scan_path)
    output_path = Path(output_path)
    mesh = trimesh.load_mesh(scan_path, force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise RuntimeError(f"Could not load vertices from {scan_path}")

    points = torch.from_numpy(vertices)
    matrix = torch.as_tensor(matrix, dtype=points.dtype)
    if postprocess_matrix is not None:
        matrix = matrix @ torch.as_tensor(
            np.asarray(postprocess_matrix), dtype=points.dtype
        )
    center = torch.as_tensor(center, dtype=points.dtype) if center is not None else None
    scale = torch.as_tensor(scale, dtype=points.dtype) if scale is not None else None
    transformed_vertices = _apply_transform(
        points,
        matrix,
        center,
        scale,
        orient_only,
        center_and_orient,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.vertices = transformed_vertices.numpy()
    mesh.export(output_path)
    return output_path


def predict_normalization_matrix(scan_path, normalizer, input_rotation=None):
    inference = _run_inference(scan_path, normalizer, input_rotation=input_rotation)
    return MatrixPrediction(
        matrix=inference["matrix"].tolist(),
        rotation_index=inference["rotation_index"],
        logits=inference["logits"].tolist(),
    )


def _run_inference(scan_path, normalizer, input_rotation=None):
    mesh = trimesh.load(scan_path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise RuntimeError(f"Could not load vertices from {scan_path}")

    points = torch.from_numpy(vertices)
    if input_rotation is not None:
        rotation = torch.as_tensor(input_rotation, dtype=points.dtype)
        points = points @ rotation

    normalized, center, scale = normalize_points(points)
    if normalizer.deterministic:
        sampled = deterministic_farthest_point_sample(normalized, normalizer.points)
    elif normalizer.sampling == "fps":
        sampled = farthest_point_sample(normalized, normalizer.points)
    else:
        sampled = random_point_sample(normalized, normalizer.points)

    pca_sampled, basis = pca_orient_points(sampled)
    pca_sampled = pca_sampled.unsqueeze(0).to(normalizer.device)

    with torch.no_grad():
        logits = normalizer.model(pca_sampled)["logits"][0].cpu()
    rotation_index = int(logits.argmax())
    up_check = None
    if normalizer.up_check:
        rotation_index, up_check = _apply_up_check(
            points, mesh.faces, basis, logits, rotation_index
        )
    rotation = ROTATION_CLASS_MATRICES[rotation_index].to(points.dtype)

    normalized_vertices = (points - center) / scale
    pca_vertices = normalized_vertices @ basis
    matrix = basis @ rotation

    return {
        "mesh": mesh,
        "points": points,
        "pca_vertices": pca_vertices,
        "basis": basis,
        "rotation": rotation,
        "matrix": matrix,
        "center": center,
        "scale": scale,
        "rotation_index": rotation_index,
        "logits": logits,
        "up_check": up_check,
    }


def _apply_up_check(points, faces, basis, logits, rotation_index):
    """Keep the best-scoring class whose Z sign matches the geometric up cue."""
    cue = up_sign_in_frame(points.numpy(), faces, basis.numpy())
    info = {
        "source": cue.source,
        "sign": cue.sign,
        "strength": round(cue.strength, 4),
        "network_index": rotation_index,
        "overridden": False,
    }
    if cue.sign is None:
        return rotation_index, info

    z_signs = ROTATION_CLASS_MATRICES[:, 2, 2]
    allowed = z_signs == cue.sign
    masked = torch.where(allowed, logits, torch.full_like(logits, -torch.inf))
    chosen = int(masked.argmax())
    info["overridden"] = chosen != rotation_index
    return chosen, info


def _apply_transform(
    points,
    matrix,
    center=None,
    scale=None,
    orient_only=False,
    center_and_orient=False,
):
    if center_and_orient:
        if center is None:
            raise RuntimeError("center is required for center_and_orient=True")
        return (points - center) @ matrix
    if orient_only:
        return points @ matrix
    if center is None or scale is None:
        raise RuntimeError("center and scale are required unless orient_only=True or center_and_orient=True")
    return ((points - center) / scale) @ matrix
