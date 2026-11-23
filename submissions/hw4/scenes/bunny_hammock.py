# For 4.7
# uv run python main.py 4_6 scenes/hw4/bunny_hammock.py

import numpy as np
import trimesh
from pathlib import Path

def make_scene():
    scene = tarp_scene()
    mesh = trimesh.load_mesh(
        Path(__file__).with_name('bunny.ply'),
        process=False)

    vertices = np.asarray(
        mesh.vertices, dtype=np.float32).copy()
    triangles = np.asarray(
        mesh.faces, dtype=np.uint32)
    normals = np.asarray(
        mesh.vertex_normals, dtype=np.float32).copy()

    # Normalize bunny height to size ~= 1.6
    bmin = vertices.min(axis=0)
    bmax = vertices.max(axis=0)
    scale = 1.6 / (bmax[1] - bmin[1])
    vertices -= (bmin + bmax) / 2
    vertices *= scale
    vertices[:, 1] -= vertices[:, 1].min()
    # Make the bunny face us
    vertices[:, 0] *= -1
    vertices[:, 2] *= -1
    normals[:, 0] *= -1
    normals[:, 2] *= -1

    scene['collision_mesh'] = {
        'vertices': np.ascontiguousarray(vertices),
        'triangles': np.ascontiguousarray(triangles),
        'vertex_normals': np.ascontiguousarray(normals),
    }

    # Give the suspended cloth a larger initial impulse.
    cloth_count = scene['cloth_grid_size'][0] * scene['cloth_grid_size'][1]
    scene['velocities'][:cloth_count, 1] = -2.5

    scene['substeps'] = 6
    scene['iterations'] = 24
    scene['static_friction'] = 0.5
    scene['kinetic_friction'] = 0.3

    scene['cam_pos'] = (4.0, 3.0, -4.0)
    scene['cam_target'] = (0, 1.5, 0)

    return scene

def tarp_scene():
    # Large horizontal cloth
    nx, ny = 80, 60
    sx, sy = 4.0, 3.0
    cloth, triangles, dx, dy = make_cloth_grid(nx, ny, sx, sy)
    cloth[:, 1] = 2.6
    cloth_count = len(cloth)
    cloth_edges, cloth_rest = make_cloth_constraints(
        nx, ny, dx, dy)

    # Two fixed anchors above the cloth
    anchors = np.array([
        [-3.0, 0.0, 0.0],
        [ 3.0, 0.0, 0.0],
    ], dtype=np.float32)

    # Four attachment vertices near the cloth's center
    attachments = [
        (0, 0, 0),
        (0, ny - 1, 0),
        (nx - 1, 0, 1),
        (nx - 1, ny - 1, 1),
    ]

    # Attach ropes to the cloth
    rope_segments = 16
    rope_parts = []
    rope_edges = []
    rope_rest = []
    anchor_ids = [cloth_count, cloth_count + 1]
    for x, y, anchor_index in attachments:
        attach_id = y * nx + x
        anchor_id = anchor_ids[anchor_index]

        a = anchors[anchor_index]
        b = cloth[attach_id]

        t = (np.arange(1, rope_segments, dtype=np.float32)
             / rope_segments)
        rope = ((1 - t[:, None]) * a
                + t[:, None] * b).astype(np.float32)

        start = cloth_count + 2 + len(rope_parts) * (rope_segments - 1)
        rope_parts.append(rope)

        ids = ([anchor_id]
            + list(range(start, start + rope_segments - 1))
            + [attach_id])

        segment_length = (np.linalg.norm(b - a) / rope_segments) * 0.25

        for i, j in zip(ids[:-1], ids[1:]):
            rope_edges.append((i, j))
            rope_rest.append(segment_length)

    positions = np.ascontiguousarray(
        np.concatenate([cloth, anchors, *rope_parts]),
        dtype=np.float32)

    rope_edges = np.array(rope_edges, dtype=np.uint32)
    constraints = np.concatenate(
        [cloth_edges, rope_edges], axis=0)
    rest_lengths = np.concatenate([
        cloth_rest,
        np.array(rope_rest, dtype=np.float32),
    ])

    # Pinn the anchors
    inv_masses = np.ones(len(positions), dtype=np.float32)
    inv_masses[anchor_ids] = 0.0

    # Downward initial velocity
    velocities = np.zeros_like(positions)
    velocities[:cloth_count, 1] = -1.0

    return {
        'positions': positions,
        'velocities': velocities,
        'inv_masses': inv_masses,

        'constraint_edges': constraints,
        'rest_lengths': rest_lengths,

        'triangles': triangles,
        'edges': rope_edges,
        'show_edges': True,
        'cloth_grid_width': nx,
        'cloth_grid_height': ny,
        'cloth_grid_size': (nx, ny),
        'spacing': (dx, dy),

        'planes': np.array([
            [0, 1, 0, -0.15],
        ], dtype=np.float32),
        'spheres': [],

        'collision_distance': 0.02,
        'contact_margin': 0.05,
        'static_friction': 0.35,
        'kinetic_friction': 0.20,

        'substeps': 8,
        'iterations': 20,

        'cam_pos': (2.5, 4.0, -3.5),
        'cam_target': (0.0, 2.0, 0.0),
        'cam_up': (0.0, 1.0, 0.0),
    }

def make_cloth_grid(nx, ny, sx, sy):
    dx, dy = sx / (nx - 1), sy / (ny - 1)
    positions = np.empty((ny, nx, 3), dtype=np.float32)
    for y in range(ny):
        for x in range(nx):
            positions[y, x] = (-sx / 2 + x * dx, 0.4, sy / 2 - y * dy)

    triangles = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            i = y * nx + x
            triangles.append((i, i + 1, i + nx))
            triangles.append((i + 1, i + nx + 1, i + nx))
    return (np.ascontiguousarray(positions.reshape(-1, 3)),
            np.asarray(triangles, dtype=np.uint32), dx, dy)

def make_cloth_constraints(nx, ny, dx, dy):
    offsets = [
        (1, 0), (0, 1),   # structural
        (1, 1), (-1, 1),  # shear
        (2, 0), (0, 2),   # bending
    ]
    edges, rest_lengths = [], []
    for y in range(ny):
        for x in range(nx):
            i = y * nx + x
            for ox, oy in offsets:
                xx, yy = x + ox, y + oy
                if 0 <= xx < nx and 0 <= yy < ny:
                    edges.append((i, yy * nx + xx))
                    rest_lengths.append(np.hypot(ox * dx, oy * dy))
    return (np.asarray(edges, dtype=np.uint32).reshape(-1, 2),
            np.asarray(rest_lengths, dtype=np.float32))