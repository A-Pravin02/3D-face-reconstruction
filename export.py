import torch
import numpy as np
import open3d as o3d


def export_obj(path: str,
               verts: torch.Tensor,
               faces: torch.Tensor,
               colors: torch.Tensor):

    with open(path, "w") as f:
        for v, c in zip(verts.numpy(), colors.numpy()):
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                    f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n")
        for face in faces.numpy():
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")  # OBJ is 1-indexed
    print(f"[Export] Saved → {path}")


def show_mesh(verts: torch.Tensor,
              faces: torch.Tensor,
              colors: torch.Tensor,
              title: str = "3DMM Result"):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices      = o3d.utility.Vector3dVector(verts.numpy())
    mesh.triangles     = o3d.utility.Vector3iVector(faces.numpy())
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.numpy())
    mesh.compute_vertex_normals()
    print(f"[Open3D] Opening viewer — rotate with left-click, zoom with scroll.")
    o3d.visualization.draw_geometries([mesh], window_name=title)


def show_mesh_spinning(verts: torch.Tensor,
                       faces: torch.Tensor,
                       colors: torch.Tensor):

    import open3d.visualization.rendering as rendering
    import time, math

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices      = o3d.utility.Vector3dVector(verts.numpy())
    mesh.triangles     = o3d.utility.Vector3iVector(faces.numpy())
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.numpy())
    mesh.compute_vertex_normals()

    vis = o3d.visualization.Visualizer()
    vis.create_window("Spinning 3D Face", width=640, height=640)
    vis.add_geometry(mesh)
    ctr = vis.get_view_control()
    ctr.set_zoom(0.8)

    for angle in range(0, 720):
        ctr.rotate(2.0, 0.0)
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.01)
    vis.destroy_window()
