import argparse
import cv2
import torch
from bfm import BFM
from landmarks import detect_landmarks, draw_landmarks
from fitter import fit
from export import export_obj, show_mesh

BFM_PATH = r"C:\Users\aprav\OneDrive\Desktop\3dmm_project\model2019_bfm.h5"


def main():
    parser = argparse.ArgumentParser(description="Fit 3DMM to a single face photo")
    parser.add_argument("--image",  required=True,        help="Path to input face image")
    parser.add_argument("--output", default="output_face.obj", help="Output OBJ path")
    parser.add_argument("--iters",  type=int, default=1000,    help="Optimizer iterations")
    parser.add_argument("--show",   action="store_true",        help="Open 3D viewer after fitting")
    args = parser.parse_args()

    
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    print(f"[Photo] Loaded {args.image}  ({img.shape[1]}×{img.shape[0]})")

    print("[dlib] Detecting landmarks ...")
    lmks, det = detect_landmarks(img)
    if lmks is None:
        raise RuntimeError("No face detected in the image. Try a clearer front-facing photo.")
    print(f"[dlib] Found {lmks.shape[0]} landmarks.")

    overlay = draw_landmarks(img.copy(), lmks)
    cv2.imwrite("landmarks_overlay.jpg", overlay)
    print("[dlib] Saved landmarks_overlay.jpg — check this looks correct before continuing.")

    bfm = BFM(BFM_PATH)
    print(f"\n[Fitting] Running {args.iters} iterations ...")
    params = fit(lmks, bfm, n_iters=args.iters, lr=0.01, verbose=True)

    verts, colors = bfm.decode(params["alpha"], params["beta"])
    print(f"\n[Result] Mesh: {verts.shape[0]:,} vertices, {bfm.triangles.shape[0]:,} faces")


    export_obj(args.output, verts, bfm.triangles, colors)
    print(f"[Done] Open {args.output} in MeshLab or Blender to see your 3D face!")

    
    if args.show:
        show_mesh(verts, bfm.triangles, colors, title="Fitted 3D Face")


if __name__ == "__main__":
    main()
