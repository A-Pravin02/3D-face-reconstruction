
import torch
from bfm import BFM
from projection import project_landmarks
from losses import total_loss


def fit(gt_lmks: torch.Tensor,
        bfm: BFM,
        n_iters: int = 1000,
        lr: float = 0.01,
        lmk_weight: float = 10.0,
        reg_weight: float = 0.01,
        verbose: bool = True):
    
    alpha       = torch.zeros(bfm.n_shape, requires_grad=True)
    beta        = torch.zeros(bfm.n_tex,   requires_grad=True)
    scale       = torch.tensor(1e-3,       requires_grad=True, dtype=torch.float32)
    rotation    = torch.tensor([1., 0., 0., 0., 1., 0.], requires_grad=True)
    translation = torch.zeros(2, requires_grad=True)

    optimizer = torch.optim.Adam(
        [alpha, beta, scale, rotation, translation], lr=lr
    )

    n_lmks = min(bfm.n_lmks, gt_lmks.shape[0])
    gt     = gt_lmks[:n_lmks]

    best_loss   = float("inf")
    best_params = None

    for i in range(n_iters):
        optimizer.zero_grad()

        verts, _      = bfm.decode(alpha, beta)
        pred_lmks_2d  = project_landmarks(
            verts, bfm.lmk_indices[:n_lmks], scale, rotation, translation
        )

        loss, l_lmk, l_reg = total_loss(
            pred_lmks_2d, gt, alpha, beta, lmk_weight, reg_weight
        )
        loss.backward()
        optimizer.step()

        lv = loss.item()
        if lv < best_loss:
            best_loss   = lv
            best_params = {
                "alpha"      : alpha.detach().clone(),
                "beta"       : beta.detach().clone(),
                "scale"      : scale.detach().clone(),
                "rotation"   : rotation.detach().clone(),
                "translation": translation.detach().clone(),
            }

        if verbose and i % 100 == 0:
            print(f"  iter {i:4d} | loss {lv:.5f} "
                  f"(lmk {l_lmk.item():.5f}, reg {l_reg.item():.5f})")

    print(f"[Fitter] Done. Best loss: {best_loss:.5f}")
    return best_params
