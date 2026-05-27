from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvoronoi
from matplotlib.collections import LineCollection
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.ops import polygonize, unary_union


# =========================
# 基础工具
# =========================

def flatten_lines(geom) -> list[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 1e-10 else []
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if g.length > 1e-10]
    if isinstance(geom, GeometryCollection):
        lines = []
        for g in geom.geoms:
            lines.extend(flatten_lines(g))
        return lines
    return []


def ensure_polygonal(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if not polys:
            return None
        return unary_union(polys)
    return None


def deduplicate_undirected_segments(segs: np.ndarray, decimals: int = 6) -> np.ndarray:
    if len(segs) == 0:
        return np.zeros((0, 4), dtype=np.float64)

    canon = []
    for s in segs:
        p0 = tuple(np.round(s[0:2], decimals))
        p1 = tuple(np.round(s[2:4], decimals))
        if p1 < p0:
            p0, p1 = p1, p0
        canon.append((*p0, *p1))
    return np.unique(np.asarray(canon, dtype=np.float64), axis=0)


def polyline_to_segments(points: np.ndarray, min_length: float = 1e-6) -> np.ndarray:
    if points is None or len(points) < 2:
        return np.zeros((0, 4), dtype=np.float64)
    segs = []
    for i in range(len(points) - 1):
        p0 = np.asarray(points[i], dtype=np.float64)
        p1 = np.asarray(points[i + 1], dtype=np.float64)
        if np.linalg.norm(p1 - p0) >= min_length:
            segs.append([p0[0], p0[1], p1[0], p1[1]])
    if not segs:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def materialize_point_sequence(seq) -> np.ndarray:
    pts = []
    for p in seq:
        if isinstance(p, np.ndarray):
            q = p.astype(np.float64).reshape(-1)
            if q.size >= 2:
                pts.append([float(q[0]), float(q[1])])
        elif isinstance(p, (list, tuple)):
            if len(p) >= 2:
                pts.append([float(p[0]), float(p[1])])
        else:
            q = list(p)
            if len(q) >= 2:
                pts.append([float(q[0]), float(q[1])])

    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


# =========================
# topology -> edges / polygon
# =========================

def topology_to_edges(topology: np.ndarray, coord_abs_thresh: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    topology = np.asarray(topology, dtype=np.float32)
    coords = topology[:, :2]
    next_raw = topology[:, 2]

    row_nonzero = np.any(np.abs(topology) > coord_abs_thresh, axis=1)
    valid_indices = np.where(row_nonzero)[0]

    if len(valid_indices) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    vertices = coords[valid_indices]
    index_map = {int(old_i): int(new_i) for new_i, old_i in enumerate(valid_indices)}

    edges = []
    for old_i in valid_indices:
        nxt_old = int(np.round(float(next_raw[old_i])))

        if nxt_old < 0 or nxt_old >= len(topology):
            continue
        if not row_nonzero[nxt_old]:
            continue
        if nxt_old not in index_map:
            continue

        i = index_map[int(old_i)]
        j = index_map[int(nxt_old)]
        p0 = vertices[i]
        p1 = vertices[j]

        if np.linalg.norm(p1 - p0) < 1e-8:
            continue

        edges.append([p0[0], p0[1], p1[0], p1[1]])

    if len(edges) == 0:
        return vertices.astype(np.float32), np.zeros((0, 4), dtype=np.float32)

    return vertices.astype(np.float32), np.asarray(edges, dtype=np.float32)


def polygon_from_topology(topology: np.ndarray) -> tuple[Polygon | MultiPolygon | None, np.ndarray, np.ndarray]:
    vertices, edges = topology_to_edges(topology)
    if len(edges) == 0:
        return None, vertices, edges

    line_geoms = [LineString([(float(e[0]), float(e[1])), (float(e[2]), float(e[3]))]) for e in edges]
    polys = list(polygonize(line_geoms))
    if not polys:
        merged = unary_union(line_geoms)
        polys = list(polygonize(merged))
    if not polys:
        return None, vertices, edges

    geom = unary_union(polys)
    geom = ensure_polygonal(geom)
    return geom, vertices, edges


# =========================
# polygon -> boundary segments
# =========================

def polygon_to_segments(poly: Polygon) -> np.ndarray:
    segs = []

    def ring_to_segments(coords):
        coords = np.asarray(coords, dtype=np.float64)
        for i in range(len(coords) - 1):
            x0, y0 = coords[i]
            x1, y1 = coords[i + 1]
            if math.hypot(x1 - x0, y1 - y0) > 1e-12:
                segs.append([x0, y0, x1, y1])

    ring_to_segments(poly.exterior.coords)
    for interior in poly.interiors:
        ring_to_segments(interior.coords)

    if not segs:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def extract_boundary_segments(geom) -> np.ndarray:
    if isinstance(geom, Polygon):
        return polygon_to_segments(geom)
    if isinstance(geom, MultiPolygon):
        arrs = [polygon_to_segments(g) for g in geom.geoms]
        arrs = [a for a in arrs if len(a) > 0]
        if not arrs:
            return np.zeros((0, 4), dtype=np.float64)
        return np.concatenate(arrs, axis=0)
    raise TypeError(f"Unsupported geometry type: {type(geom)}")


# =========================
# GVD
# =========================

def clip_and_split_segments_by_shape(
    segments: np.ndarray,
    shape_geom,
    canvas_half_extent: float,
    min_length: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    canvas_box = box(
        -canvas_half_extent, -canvas_half_extent,
         canvas_half_extent,  canvas_half_extent
    )

    all_parts, inside_parts, outside_parts = [], [], []

    for s in segments:
        line = LineString([(s[0], s[1]), (s[2], s[3])]).intersection(canvas_box)
        if line.is_empty:
            continue

        for part in flatten_lines(line):
            if part.length < min_length:
                continue

            arr = polyline_to_segments(np.asarray(part.coords, dtype=np.float64), min_length)
            if len(arr) > 0:
                all_parts.append(arr)

            inter_in = part.intersection(shape_geom)
            for g in flatten_lines(inter_in):
                if g.length >= min_length:
                    arr_in = polyline_to_segments(np.asarray(g.coords, dtype=np.float64), min_length)
                    if len(arr_in) > 0:
                        inside_parts.append(arr_in)

            inter_out = part.difference(shape_geom)
            for g in flatten_lines(inter_out):
                if g.length >= min_length:
                    arr_out = polyline_to_segments(np.asarray(g.coords, dtype=np.float64), min_length)
                    if len(arr_out) > 0:
                        outside_parts.append(arr_out)

    all_segments = np.concatenate(all_parts, axis=0) if all_parts else np.zeros((0, 4), dtype=np.float64)
    inside_segments = np.concatenate(inside_parts, axis=0) if inside_parts else np.zeros((0, 4), dtype=np.float64)
    outside_segments = np.concatenate(outside_parts, axis=0) if outside_parts else np.zeros((0, 4), dtype=np.float64)

    return (
        deduplicate_undirected_segments(all_segments),
        deduplicate_undirected_segments(inside_segments),
        deduplicate_undirected_segments(outside_segments),
    )


def build_segment_voronoi_segments(
    shape_geom,
    shape_segments: np.ndarray,
    canvas_half_extent: float,
    scale: float = 100000.0,
    curved_edge_max_distance: float = 0.02,
    min_length: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(shape_segments) == 0:
        z = np.zeros((0, 4), dtype=np.float64)
        return z, z, z

    pv = pyvoronoi.Pyvoronoi(int(scale))
    for s in shape_segments:
        pv.AddSegment([[float(s[0]), float(s[1])], [float(s[2]), float(s[3])]])
    pv.Construct()

    vertices = pv.GetVertices()
    edges = pv.GetEdges()
    raw_parts = []

    for edge_index, edge in enumerate(edges):
        if not edge.is_primary:
            continue
        if edge.start < 0 or edge.end < 0:
            continue

        start_v = vertices[edge.start]
        end_v = vertices[edge.end]

        if edge.is_linear:
            pts = np.asarray(
                [
                    [float(start_v.X), float(start_v.Y)],
                    [float(end_v.X), float(end_v.Y)],
                ],
                dtype=np.float64,
            )
        else:
            try:
                curved = pv.DiscretizeCurvedEdge(
                    edge_index,
                    float(curved_edge_max_distance),
                    1.0 / float(scale),
                )
            except TypeError:
                try:
                    curved = pv.DiscretizeCurvedEdge(edge_index, float(curved_edge_max_distance))
                except Exception:
                    continue
            except Exception:
                continue
            pts = materialize_point_sequence(curved)

        segs = polyline_to_segments(pts, min_length=min_length)
        if len(segs) > 0:
            raw_parts.append(segs)

    raw_voronoi = np.concatenate(raw_parts, axis=0) if raw_parts else np.zeros((0, 4), dtype=np.float64)
    raw_voronoi = deduplicate_undirected_segments(raw_voronoi)

    return clip_and_split_segments_by_shape(
        segments=raw_voronoi,
        shape_geom=shape_geom,
        canvas_half_extent=canvas_half_extent,
        min_length=min_length,
    )


# =========================
# sampling
# =========================

def segment_lengths(segments: np.ndarray) -> np.ndarray:
    if len(segments) == 0:
        return np.zeros((0,), dtype=np.float64)
    d = segments[:, 2:4] - segments[:, 0:2]
    return np.linalg.norm(d, axis=1)


def sample_points_on_segments(segments: np.ndarray, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    if len(segments) == 0 or num_samples <= 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 4), dtype=np.float64)

    lengths = segment_lengths(segments)
    total = lengths.sum()
    if total < 1e-12:
        idx = np.random.randint(0, len(segments), size=num_samples)
    else:
        idx = np.random.choice(len(segments), size=num_samples, p=lengths / total)

    chosen = segments[idx]
    t = np.random.rand(num_samples, 1)
    pts = (1.0 - t) * chosen[:, 0:2] + t * chosen[:, 2:4]
    return pts.astype(np.float64), chosen.astype(np.float64)


# =========================
# drawing
# =========================

def draw_edges(ax, edges: np.ndarray, color: str = "tab:blue", alpha: float = 1.0, linewidth: float = 1.5):
    if edges is None or len(edges) == 0:
        return
    lines = [[(e[0], e[1]), (e[2], e[3])] for e in edges]
    lc = LineCollection(lines, colors=color, linewidths=linewidth, alpha=alpha)
    ax.add_collection(lc)


def draw_vertices(ax, vertices: np.ndarray, color: str = "tab:red", show_idx: bool = True, size: float = 25):
    if vertices is None or len(vertices) == 0:
        return
    ax.scatter(vertices[:, 0], vertices[:, 1], c=color, s=size)
    if show_idx:
        for i, p in enumerate(vertices):
            ax.text(float(p[0]), float(p[1]), str(i), fontsize=8, color="black")


def style_ax(ax, title: str):
    ax.set_title(title)
    ax.set_xlim([-1.05, 1.05])
    ax.set_ylim([-1.05, 1.05])
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)


# =========================
# main visualization
# =========================

def visualize_reconstructed_shape_and_gvd(
    npz_path: str | Path,
    save_path: str | Path | None = None,
    canvas_half_extent: float = 1.0,
    num_edge_samples: int = 300,
    num_gvd_samples: int = 300,
    pyvoronoi_scale: float = 100000.0,
    curved_edge_max_distance: float = 0.02,
    min_gvd_seg_length: float = 1e-3,
    show: bool = True,
):
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as pack:
        if "edge_topology" not in pack:
            raise KeyError(f"{npz_path} missing 'edge_topology'")
        edge_topology = np.asarray(pack["edge_topology"], dtype=np.float32)

    shape_geom, vertices, topo_edges = polygon_from_topology(edge_topology)
    if shape_geom is None:
        raise RuntimeError("Failed to reconstruct polygon from edge_topology.")

    boundary_segments = extract_boundary_segments(shape_geom)

    _, gvd_inside, _ = build_segment_voronoi_segments(
        shape_geom=shape_geom,
        shape_segments=boundary_segments,
        canvas_half_extent=float(canvas_half_extent),
        scale=float(pyvoronoi_scale),
        curved_edge_max_distance=float(curved_edge_max_distance),
        min_length=float(min_gvd_seg_length),
    )

    edge_sampled, _ = sample_points_on_segments(boundary_segments, int(num_edge_samples))
    gvd_sampled, _ = sample_points_on_segments(gvd_inside, int(num_gvd_samples))

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    ax = axes[0, 0]
    draw_edges(ax, topo_edges, color="tab:blue", alpha=0.9, linewidth=1.6)
    draw_vertices(ax, vertices, color="tab:red", show_idx=True)
    style_ax(ax, "Topology reconstructed edges + vertices")

    ax = axes[0, 1]
    draw_edges(ax, boundary_segments, color="black", alpha=0.9, linewidth=1.6)
    style_ax(ax, f"Reconstructed object boundary ({len(boundary_segments)} segs)")

    ax = axes[0, 2]
    draw_edges(ax, boundary_segments, color="black", alpha=0.35, linewidth=1.2)
    draw_edges(ax, gvd_inside, color="tab:green", alpha=0.9, linewidth=1.2)
    style_ax(ax, f"GVD inside shape ({len(gvd_inside)} segs)")

    ax = axes[1, 0]
    draw_edges(ax, boundary_segments, color="black", alpha=0.5, linewidth=1.0)
    if len(edge_sampled) > 0:
        ax.scatter(edge_sampled[:, 0], edge_sampled[:, 1], s=10, c="tab:red", alpha=0.9)
    style_ax(ax, f"Sampled on object boundary ({len(edge_sampled)} pts)")

    ax = axes[1, 1]
    draw_edges(ax, boundary_segments, color="black", alpha=0.25, linewidth=1.0)
    draw_edges(ax, gvd_inside, color="tab:green", alpha=0.8, linewidth=1.2)
    if len(gvd_sampled) > 0:
        ax.scatter(gvd_sampled[:, 0], gvd_sampled[:, 1], s=10, c="tab:purple", alpha=0.9)
    style_ax(ax, f"Sampled on GVD inside ({len(gvd_sampled)} pts)")

    ax = axes[1, 2]
    draw_edges(ax, boundary_segments, color="black", alpha=0.45, linewidth=1.0)
    draw_edges(ax, gvd_inside, color="tab:green", alpha=0.8, linewidth=1.2)
    if len(edge_sampled) > 0:
        ax.scatter(edge_sampled[:, 0], edge_sampled[:, 1], s=10, c="tab:red", alpha=0.9, label=f"edge ({len(edge_sampled)})")
    if len(gvd_sampled) > 0:
        ax.scatter(gvd_sampled[:, 0], gvd_sampled[:, 1], s=10, c="tab:purple", alpha=0.9, label=f"gvd ({len(gvd_sampled)})")
    if len(edge_sampled) > 0 or len(gvd_sampled) > 0:
        ax.legend(loc="upper right", fontsize=8)
    style_ax(ax, "Boundary + GVD + sampled points")

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=220)
        print(f"saved -> {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, required=True)
    parser.add_argument("--save", type=str, default="")
    parser.add_argument("--num_edge_samples", type=int, default=300)
    parser.add_argument("--num_gvd_samples", type=int, default=300)
    parser.add_argument("--no_show", action="store_true")
    args = parser.parse_args()

    visualize_reconstructed_shape_and_gvd(
        npz_path=args.npz,
        save_path=args.save if args.save else None,
        num_edge_samples=args.num_edge_samples,
        num_gvd_samples=args.num_gvd_samples,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()